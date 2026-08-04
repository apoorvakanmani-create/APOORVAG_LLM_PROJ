"""
Phase 3, Points 13-15: the answering pipeline.

  13  Route by chunk type -- if the best evidence is a figure, the question and
      the actual image go to the vision model; if it is prose, the text context
      goes to the generator. One flow handles both, which is what makes the
      system multimodal rather than two systems bolted together.
  14  Generate a pedagogical answer -- Class-6 language, grounded only in the
      retrieved context, with the source cited.
  15  Diagram questions end to end -- "label the parts in Fig. 4.7" retrieves
      the figure, passes the image bytes to the VLM, and returns an explanation.

Two design decisions worth knowing:

* **Text context is supplied on both routes.** The plan routes on the best hit,
  but answering a diagram question from pixels alone throws away the prose that
  explains the figure. The route decides *which model runs and whether an image
  is attached*; retrieved prose is offered as supporting context either way.

* **Citations are attached by code, not written by the model.** A 2B model asked
  to cite invents plausible chapter and figure numbers. The model explains; the
  citation comes from the retrieval metadata, so every source line is verifiable
  by construction.

    python src/answer.py "why do we need to eat food?"
    python src/answer.py "label the parts of a compass" --chapter 4
    python src/answer.py "what is a habitat?" --backend stub
"""

import argparse
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from PIL import Image

from guardrail import (DEFAULT_THRESHOLD, ScopeDecision, build_corpus_vocabulary,
                       check_scope, covered_chapters, decline_message)
from retrieve import PROJECT_ROOT, RetrievedChunk, Retriever

MAX_CONTEXT_CHUNKS = 4
MAX_CONTEXT_CHARS = 2400   # keeps the prompt inside a small model's context

# Point 15's own example -- "Label the parts of the flower in Figure 7.2" -- is a
# question whose *wording* announces it is about a picture. Distance alone misses
# that: "label the parts of a compass" ranked the fragment "between the magnet
# and the compass needle" above the actual compass figures, which would have
# sent a diagram question down the text route. When the phrasing is explicit and
# a figure is present in the evidence, the figure wins.
DIAGRAM_INTENT = re.compile(
    r"\b(label|labell?ed|diagram|figure|fig\.?|picture|photo|image|illustrat\w*|"
    r"shown|show me|draw\w*|parts of)\b",
    re.IGNORECASE,
)

# Above this length the wording no longer characterises the whole question, so
# the override is not applied. See the note where it is used.
DIAGRAM_INTENT_MAX_CHARS = 220

# Written to discourage the two failure modes seen while building point 8:
# restating the instructions back, and inventing detail that is not present.
ANSWER_INSTRUCTIONS = (
    "You are helping a Class 6 student (about 11 years old) understand their "
    "science textbook.\n"
    "Rules:\n"
    "- Use only the information in the CONTEXT below. If the context does not "
    "answer the question, say so plainly.\n"
    "- Write 2-4 short sentences in simple language. Explain any hard word.\n"
    "- Do not invent figure numbers, chapter names, page numbers or facts.\n"
    "- Answer directly. Do not repeat these rules or the question."
)


@dataclass
class AnswerResult:
    question: str
    answer: str
    route: str                      # "text", "image", "refused", "no_evidence"
    evidence: List[RetrievedChunk] = field(default_factory=list)
    image_used: Optional[str] = None
    routed_by: str = "distance"     # or "diagram_intent" -- recorded so an
                                    # overridden route is visible, not silent
    scope: Optional[ScopeDecision] = None

    @property
    def refused(self):
        return self.route == "refused"

    @property
    def citations(self):
        """Deduplicated source list, in the order the evidence was ranked."""
        seen, out = set(), []
        for chunk in self.evidence:
            cite = chunk.citation
            if cite not in seen:
                seen.add(cite)
                out.append(cite)
        return out

    def render(self, width=88):
        lines = [f"Q: {self.question}", ""]
        # A refusal is already formatted for the student; don't reflow it.
        if self.refused:
            lines += self.answer.splitlines()
            if self.scope:
                lines += ["", f"[refused: {self.scope.reason}"
                              + (" (borderline)" if self.scope.borderline else "") + "]"]
            return "\n".join(lines)

        lines += textwrap.wrap(self.answer, width) or ["(no answer produced)"]
        if self.image_used:
            lines += ["", f"Figure shown to the vision model: {self.image_used}"]
        if self.citations:
            lines += ["", "Sources:"]
            lines += [f"  - {c}" for c in self.citations]
        lines += ["", f"[route: {self.route} (by {self.routed_by})]"]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Generator backends
# ---------------------------------------------------------------------------

class Qwen2VLBackend:
    """Qwen2-VL-2B serves both routes: it answers text-only prompts and accepts
    an image when one is attached. Using one model for both keeps a single
    weight set resident, which is what makes this run at all on a T4 -- and it
    is already downloaded from point 8. On a GPU box, swap the text route to
    Qwen2.5-7B-Instruct (the Phase 0 primary) for better prose."""

    name = "qwen2-vl"
    model_id = "Qwen/Qwen2-VL-2B-Instruct"

    def __init__(self):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=dtype
        ).to(self.device)
        self.model.eval()

    def generate(self, prompt, image=None, max_new_tokens=220):
        content = ([{"type": "image"}] if image is not None else []) + \
                  [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=[image] if image is not None else None,
            return_tensors="pt",
        ).to(self.device)

        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                # Greedy decoding on a 2B model degenerates into loops: one real
                # answer came back as "(iii) Fresh fruit (iii) Canned fruit"
                # repeated ~20 times, burning 524 seconds to emit nothing. These
                # bound it without introducing sampling randomness, which would
                # cost the run-to-run determinism a benchmark needs.
                repetition_penalty=1.15,
                no_repeat_ngram_size=6,
            )
        trimmed = generated[0][inputs["input_ids"].shape[1]:]
        return self.processor.decode(trimmed, skip_special_tokens=True).strip()


class StubBackend:
    """No model. Echoes the route and context size so routing, prompt assembly
    and citation handling can be exercised without paying for inference."""

    name = "stub"
    model_id = "stub/none"
    device = "cpu"

    def generate(self, prompt, image=None, max_new_tokens=220):
        kind = "IMAGE+TEXT" if image is not None else "TEXT-ONLY"
        return (f"[stub {kind} answer] prompt was {len(prompt)} chars; "
                f"image attached: {image is not None}.")


class OpenAIBackend:
    """GPT-4o-mini via the OpenAI API -- text and vision in one model.

    Two roles in this project:
      * the Phase 0 "upper-bound baseline" the local lane is measured against;
      * the recommended generator for the **quiz path**, where Qwen2-VL-2B
        produced factually wrong items (an MCQ keyed to "repel" when the answer
        depends on pole orientation; a short answer claiming a magnet cannot move
        steel balls through cardboard, which is the opposite of the activity it
        came from).

    The key is read from the OPENAI_API_KEY environment variable. It is never
    taken as an argument, printed, or written to any output file.
    """

    name = "gpt-4o-mini"
    model_id = "gpt-4o-mini"
    device = "api"

    def __init__(self, model_id=None):
        import os

        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit(
                "OPENAI_API_KEY is not set.\n"
                "Set it yourself in your shell -- do not paste it into a chat:\n"
                "  PowerShell:  $env:OPENAI_API_KEY = '<your key>'\n"
                "  bash:        export OPENAI_API_KEY='<your key>'\n"
                "Then re-run. The key is read from the environment only."
            )
        try:
            from openai import OpenAI
        except ImportError:
            raise SystemExit("The 'openai' package is required: pip install openai")

        self.model_id = model_id or self.model_id
        self.client = OpenAI()

    @staticmethod
    def _data_uri(image):
        """Inline the figure as a data URI so no image is uploaded anywhere
        except in the request itself."""
        import base64
        import io

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    def generate(self, prompt, image=None, max_new_tokens=400):
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            content.insert(0, {
                "type": "image_url",
                "image_url": {"url": self._data_uri(image)},
            })

        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_new_tokens,
            temperature=0,        # deterministic: this is a benchmark, not a demo
        )
        return (response.choices[0].message.content or "").strip()


BACKENDS = {
    "qwen2-vl": Qwen2VLBackend,
    "gpt-4o-mini": OpenAIBackend,
    "stub": StubBackend,
}


# ---------------------------------------------------------------------------
# Answerer
# ---------------------------------------------------------------------------

class Answerer:
    def __init__(self, backend=None, retriever=None, scope_classifier=None):
        self.retriever = retriever or Retriever()
        self.backend = backend or StubBackend()
        # Optional stage 3, used only inside the guardrail's overlap band.
        # Left off by default: it costs an extra model call per ambiguous
        # question and has not been measured (see guardrail.py).
        self.scope_classifier = scope_classifier
        self._chapter_cache = None
        self._vocabulary = None

    def _corpus_vocabulary(self):
        """Built once per Answerer. Required for the guardrail's stage 2 -- without
        it `check_scope` silently falls back to single-stage distance, which is
        exactly the bug this caches around: the two-stage logic was measured in
        calibration but never reached the live pipeline, so a narrative question
        ("Why did the doctor give calcium tablets to Gourav?") was still refused."""
        if self._vocabulary is None:
            self._vocabulary = build_corpus_vocabulary(self.retriever)
        return self._vocabulary

    def _chapters(self):
        """Cached -- the decline message needs it, and scanning the collection
        on every refusal would be wasteful."""
        if self._chapter_cache is None:
            self._chapter_cache = covered_chapters(self.retriever)
        return self._chapter_cache

    # -- point 14: prompt assembly -----------------------------------------
    def build_prompt(self, question, chunks, has_image):
        """Numbered context blocks. Each is labelled with its modality so the
        model knows a figure line describes a picture rather than prose."""
        blocks, used = [], 0
        for i, chunk in enumerate(chunks, 1):
            label = "FIGURE" if chunk.type == "image" else "TEXTBOOK"
            body = chunk.text.strip()
            if used + len(body) > MAX_CONTEXT_CHARS:
                body = body[: max(0, MAX_CONTEXT_CHARS - used)]
            if not body:
                break
            used += len(body)
            blocks.append(f"[{i}] ({label}) {body}")

        parts = [ANSWER_INSTRUCTIONS, "", "CONTEXT:", "\n".join(blocks), ""]
        if has_image:
            parts.append(
                "The picture above is the figure this question is about. "
                "Describe what it actually shows."
            )
        parts.append(f"QUESTION: {question}")
        parts.append("ANSWER:")
        return "\n".join(parts)

    def load_pinned_figure(self, figure_path, chunks):
        """Load a caller-specified figure, returning (image, path) or None.

        Falls through to normal routing if the file is missing, rather than
        failing the question outright.
        """
        path = PROJECT_ROOT / Path(str(figure_path).replace("\\", "/"))
        if not path.exists():
            return None
        try:
            with Image.open(path) as img:
                return img.convert("RGB"), str(figure_path)
        except Exception:
            return None

    # -- point 15: load the figure the VLM will look at --------------------
    def load_image(self, chunk):
        if not chunk.image_path:
            return None, None
        # Manifests written on Windows may carry backslashes, which are ordinary
        # filename characters on Linux -- normalise before resolving.
        path = PROJECT_ROOT / Path(chunk.image_path.replace("\\", "/"))
        if not path.exists():
            return None, None
        try:
            with Image.open(path) as img:
                return img.convert("RGB"), chunk.image_path
        except Exception:
            return None, None

    # -- point 13: route, then generate -----------------------------------
    def answer(self, question, k=MAX_CONTEXT_CHUNKS, chapter=None, subject=None,
               threshold=DEFAULT_THRESHOLD, figure_path=None):
        """`figure_path` pins the figure the question is about.

        Evaluation items on the diagram track name their figure, but retrieval
        cannot recover it from the question text: "What kind of natural region is
        shown in this photograph?" does not say *which* photograph. Left to
        similarity, the benchmark showed the mountain photo for the desert and
        coast questions too, and the correct figure reached the model in only 1
        of 9 diagram items -- so the track was measuring retrieval, not diagram
        comprehension. A real student is looking at a specific figure; when the
        caller knows which, it is passed rather than guessed at.
        """
        chunks = self.retriever.retrieve(
            question, k=k, chapter=chapter, subject=subject
        )

        # Phase 4, points 16-17. Checked before any generation: the point is to
        # not spend a model call inventing an answer we have no evidence for.
        # threshold=None disables the guardrail (useful for evaluation runs).
        if threshold is not None:
            scope = check_scope(
                chunks, threshold,
                question=question,
                vocabulary=self._corpus_vocabulary(),
                classifier=self.scope_classifier,
            )
            if not scope.in_scope:
                return AnswerResult(
                    question=question,
                    answer=decline_message(self._chapters()),
                    route="refused",
                    evidence=chunks,
                    scope=scope,
                )
        else:
            scope = None

        if not chunks:
            return AnswerResult(
                question=question,
                answer=decline_message(self._chapters()),
                route="no_evidence",
                scope=scope,
            )

        # A pinned figure wins outright: the caller knows which figure the
        # question refers to, and no similarity score should override that.
        if figure_path:
            pinned = self.load_pinned_figure(figure_path, chunks)
            if pinned is not None:
                image, image_path = pinned
                prompt = self.build_prompt(question, chunks, has_image=True)
                try:
                    text = self.backend.generate(prompt, image=image)
                except Exception as exc:
                    return AnswerResult(question=question,
                                        answer=f"Generation failed: {exc}",
                                        route="image", evidence=chunks,
                                        image_used=image_path,
                                        routed_by="pinned_figure", scope=scope)
                return AnswerResult(question=question,
                                    answer=clean_answer(text, question),
                                    route="image", evidence=chunks,
                                    image_used=image_path,
                                    routed_by="pinned_figure", scope=scope)

        best, routed_by = chunks[0], "distance"

        # Explicit diagram wording overrides distance, provided a figure is
        # actually among the evidence -- never fabricate an image route.
        #
        # Only for questions short enough that the wording describes the whole
        # question. A long multi-part item can mention a figure in one sub-part
        # while asking something else entirely: a 766-character grouping exercise
        # was routed to the VLM because the word "image" appeared 400 characters
        # in, and came back "The picture shows a mountain goat standing on a
        # wooden platform" -- fluent, and no answer to the question asked.
        if (best.type != "image"
                and len(question) <= DIAGRAM_INTENT_MAX_CHARS
                and DIAGRAM_INTENT.search(question)):
            figure = next((c for c in chunks if c.type == "image"), None)
            if figure is not None:
                best, routed_by = figure, "diagram_intent"

        image, image_path = (None, None)
        if best.type == "image":
            image, image_path = self.load_image(best)

        # Route names what actually ran. A figure whose file is missing degrades
        # to the text route using its description rather than failing outright.
        route = "image" if image is not None else "text"

        prompt = self.build_prompt(question, chunks, has_image=image is not None)
        try:
            text = self.backend.generate(prompt, image=image)
        except Exception as exc:
            return AnswerResult(
                question=question,
                answer=f"Generation failed: {exc}",
                route=route,
                evidence=chunks,
                image_used=image_path,
                routed_by=routed_by,
                scope=scope,
            )

        return AnswerResult(
            question=question,
            answer=clean_answer(text, question),
            route=route,
            evidence=chunks,
            image_used=image_path,
            routed_by=routed_by,
            # Attached on success too, not just on refusal: the benchmark uses
            # the retrieval distance of answered items to relate answer quality
            # to evidence strength.
            scope=scope,
        )


def clean_answer(text, question):
    """Strip the leading echoes small models emit -- a repeated 'ANSWER:' tag or
    the question restated -- so the citation block reads cleanly."""
    out = text.strip()
    for prefix in ("ANSWER:", "Answer:"):
        if out.startswith(prefix):
            out = out[len(prefix):].strip()
    if out.lower().startswith(question.strip().lower()):
        out = out[len(question):].lstrip(" :-\n")
    return out.strip()


def main():
    parser = argparse.ArgumentParser(description="Answer a question from the textbook index.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=MAX_CONTEXT_CHUNKS)
    parser.add_argument("--chapter", type=int)
    parser.add_argument("--subject")
    parser.add_argument("--backend", choices=sorted(BACKENDS), default="qwen2-vl")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="syllabus guardrail distance cutoff (Phase 4)")
    parser.add_argument("--no-guardrail", action="store_true",
                        help="answer regardless of scope (for evaluation runs)")
    args = parser.parse_args()

    answerer = Answerer(backend=BACKENDS[args.backend]())
    result = answerer.answer(
        args.question, k=args.k, chapter=args.chapter, subject=args.subject,
        threshold=None if args.no_guardrail else args.threshold,
    )
    print()
    print(result.render())


if __name__ == "__main__":
    main()
