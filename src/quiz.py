"""
Phase 5, Points 18-20: quiz / flashcard generator.

  18  Take a chapter, pull its content, produce MCQs, short-answer questions
      and flashcards.
  19  Include diagram-based questions by pulling figures from the chapter.
  20  Emit structured items: question, answer, difficulty, source section/figure.

    python src/quiz.py --chapter 4 --mcq 3 --short 2 --flashcards 2 --diagram 2
    python src/quiz.py --chapter 4 --backend stub        # no model needed
    python src/quiz.py --chapter 4 --out results/quiz_ch4.json

Deviation from the plan, stated plainly: **this is not built on LangChain.**
The plan names LangChain agents, but there is no agentic loop here -- no tool
selection, no multi-step planning, no memory. The work is "select chapter
content, call a model once per item, parse the reply", which is direct code. The
rest of this pipeline is framework-free (chromadb + sentence-transformers +
transformers), and adding a large dependency to wrap a single generation step
would add version churn without making anything clearer. `QuizGenerator` takes a
retriever and a backend by injection, so wrapping it in a LangChain chain later
is straightforward if the write-up needs that.

Two reliability decisions, both learned from point 8's output:

* **One model call per item, not one call for the whole quiz.** Asked for a JSON
  array of ten items, a 2B model produces truncated or malformed JSON and the
  entire batch is lost. Per-item calls with a flat `FIELD: value` format isolate
  each failure, and a bad item is dropped rather than poisoning the set.
* **Content selection does not go through similarity search.** Building a quiz
  from a chapter is not a query -- there is no question to embed. Chunks are read
  straight out of the collection filtered by chapter, then sampled across
  distinct sections so the quiz spreads over the chapter instead of clustering
  on whatever a synthetic query happened to match.
"""

import argparse
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

from PIL import Image

from retrieve import PROJECT_ROOT, RetrievedChunk, Retriever

RESULTS_DIR = PROJECT_ROOT / "results"
DIFFICULTIES = ("easy", "medium", "hard")
MAX_SOURCE_CHARS = 1100

# --------------------------------------------------------------------------
# Source-quality gate.
#
# Applied to quiz sources ONLY, never to retrieval: a short fragment can still
# be the best answer to a specific question, so filtering the index would cost
# recall. Writing a *question* from a fragment is different -- it needs
# self-contained explanatory prose.
#
# Both thresholds come from measuring chapter 4's 29 chunks against the two
# failures in the first real run:
#   * "Pencil Wood Eraser Rubber Fig. 4.3 ... Record your observations" -- table
#     labels, 122 chars, 23.5% function words. The model invented iron/steel/
#     copper content that was nowhere in this source.
#   * An Activity 4.5 chunk cut off at "...unlike poles of two magnets, that is,"
#     -- 919 chars of good prose whose actual rule was truncated away, producing
#     an MCQ keyed to "repel" when the answer depends on pole orientation.
# --------------------------------------------------------------------------
MIN_SOURCE_CHARS = 300
MIN_FUNCTION_RATIO = 0.28
SENTENCE_ENDINGS = (".", "!", "?", '"', "”")

# Prose carries function words; a list of table headings or keywords does not.
FUNCTION_WORDS = frozenset("""
the a an of and or to in on for with by is are was were be been being it its this
that as at from we you they he she has have had do does did not but if then so
than there their them these those which who what when how can will would could
into over under about between each other some any all more most may might should
""".split())


def source_quality(text):
    """(ok, reason). Reasons are returned so a filtered-out chunk can be
    reported rather than silently vanishing."""
    stripped = (text or "").strip()
    if len(stripped) < MIN_SOURCE_CHARS:
        return False, f"too short ({len(stripped)} chars)"

    words = re.findall(r"[a-z']+", stripped.lower())
    if not words:
        return False, "no words"
    ratio = sum(1 for w in words if w in FUNCTION_WORDS) / len(words)
    if ratio < MIN_FUNCTION_RATIO:
        return False, f"reads as labels/keywords, not prose ({ratio:.0%} function words)"

    # A chunk cut off mid-sentence may have lost the very fact a question needs.
    if not stripped.endswith(SENTENCE_ENDINGS):
        return False, "truncated mid-sentence"

    return True, ""


@dataclass
class QuizItem:
    """Point 20's structured record. `source_*` fields come from retrieval
    metadata, never from the model, so provenance is always real."""

    kind: str                       # mcq | short_answer | flashcard
    question: str
    answer: str
    difficulty: str
    chapter_number: int
    chapter_title: str
    source_type: str                # text | figure
    source_citation: str
    options: List[str] = field(default_factory=list)
    source_section: Optional[str] = None
    image_path: Optional[str] = None

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Prompts. Flat labelled fields, because a 2B model does not reliably emit JSON.
# ---------------------------------------------------------------------------

_BASE_RULES = (
    "You are writing practice questions for a Class 6 student (about 11 years "
    "old) from their science textbook.\n"
    "Rules:\n"
    "- Base the question ONLY on the SOURCE below. Do not add outside facts.\n"
    "- Simple language, one clear idea per question.\n"
    "- Do not mention 'the source', 'the text' or 'the passage'. Ask about the "
    "science itself.\n"
    "- Fill in every field. Do not add any other text.\n"
)

MCQ_PROMPT = _BASE_RULES + (
    "\nReply in exactly this format:\n"
    "QUESTION: <the question>\n"
    "A: <option>\n"
    "B: <option>\n"
    "C: <option>\n"
    "D: <option>\n"
    "CORRECT: <A, B, C or D>\n"
    "DIFFICULTY: <easy, medium or hard>\n"
)

SHORT_PROMPT = _BASE_RULES + (
    "\nReply in exactly this format:\n"
    "QUESTION: <a question answerable in one or two sentences>\n"
    "ANSWER: <the answer, one or two sentences>\n"
    "DIFFICULTY: <easy, medium or hard>\n"
)

FLASHCARD_PROMPT = _BASE_RULES + (
    "\nReply in exactly this format:\n"
    "FRONT: <a term or short question>\n"
    "BACK: <a short definition or answer>\n"
    "DIFFICULTY: <easy, medium or hard>\n"
)

DIAGRAM_PROMPT = (
    "You are writing a practice question about a picture from a Class 6 science "
    "textbook. The picture is shown above.\n"
    "Rules:\n"
    "- Ask about what is actually visible in the picture.\n"
    "- Do not invent labels, figure numbers or details that are not shown.\n"
    "- Simple language for an 11-year-old.\n"
    "- Fill in every field. Do not add any other text.\n"
    "\nReply in exactly this format:\n"
    "QUESTION: <a question about the picture>\n"
    "ANSWER: <the answer>\n"
    "DIFFICULTY: <easy, medium or hard>\n"
)


def parse_fields(raw):
    """Pull `LABEL: value` pairs out of a model reply.

    Tolerant on purpose: labels may arrive in any case, and a value may wrap
    onto following lines. Unlabelled trailing chatter is ignored rather than
    treated as an error, since small models like to add a closing remark.
    """
    fields, current = {}, None
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = re.match(r"^([A-Za-z][A-Za-z_ ]{0,14}):\s*(.*)$", stripped)
        if match:
            current = match.group(1).strip().upper().replace(" ", "_")
            fields[current] = match.group(2).strip()
        elif current:
            fields[current] = (fields[current] + " " + stripped).strip()
    return fields


def _normalise_option(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def mcq_options_valid(question, options):
    """Reject the option-set defects a 2B model actually produced.

    Observed in real output, all with a valid CORRECT letter so the earlier
    checks passed them:
      * identical duplicate distractors ("C) The compass needle does not move."
        and "D) The compass needle does not move.") -- two of two MCQs in one run
      * a yes/no question padded to four options, where C and D just restate the
        question as a statement
    A duplicated option makes the item unanswerable, so these are dropped rather
    than patched -- there is no honest way to invent a replacement distractor.
    """
    normalised = [_normalise_option(o) for o in options]
    if len(set(normalised)) < 4:
        return False

    # An option that merely echoes the question stem is filler, not a choice.
    stem = _normalise_option(question)
    if stem and any(n == stem or (len(n) > 20 and n in stem) or
                    (len(stem) > 20 and stem in n) for n in normalised):
        return False

    # Yes/No belongs in a short-answer item; as a 4-option MCQ the other two
    # options are necessarily padding.
    if {"yes", "no"} <= set(normalised):
        return False

    return True


def clean_difficulty(value):
    """Model-proposed difficulty, validated against the allowed set.

    Worth knowing for Phase 6: this label is the model's own guess and is only
    weakly grounded -- it is not a measured property of the question. Treat it
    as a hint, not as ground truth.
    """
    got = (value or "").strip().lower()
    if not got:
        return "medium"
    # Prefer the first word: trailing chatter often gets merged into this field
    # ("easy Hope this helps!"), and a plain substring scan would mis-read a
    # phrase like "not easy, quite hard" as "easy".
    first = re.split(r"[^a-z]+", got)[0] if re.split(r"[^a-z]+", got) else ""
    if first in DIFFICULTIES:
        return first
    found = [(got.index(level), level) for level in DIFFICULTIES if level in got]
    return min(found)[1] if len(found) == 1 else "medium"


class QuizGenerator:
    def __init__(self, backend, retriever=None, seed=None):
        self.backend = backend
        self.retriever = retriever or Retriever()
        self.random = random.Random(seed)

    # -- content selection (point 18) --------------------------------------
    def chapter_chunks(self, chapter, kind):
        """All chunks of one modality for a chapter, straight from the store.

        Deliberately not a similarity query: a quiz has no question to embed,
        and a synthetic query would bias every item toward one corner of the
        chapter.
        """
        where = {"$and": [{"chapter_number": chapter}, {"type": kind}]}
        if kind == "image":
            where["$and"].append({"is_decorative": False})

        got = self.retriever.collection.get(
            where=where, include=["documents", "metadatas"]
        )
        return [
            RetrievedChunk.from_chroma(doc, meta, 0.0)
            for doc, meta in zip(got["documents"], got["metadatas"])
        ]

    def spread_over_sections(self, chunks, n):
        """Pick n chunks covering as many distinct sections as possible, so a
        quiz samples the chapter rather than one dense passage."""
        by_section = {}
        for chunk in chunks:
            by_section.setdefault(chunk.section or "", []).append(chunk)

        sections = sorted(by_section)
        self.random.shuffle(sections)

        picked, exhausted = [], False
        while len(picked) < n and not exhausted:
            exhausted = True
            for section in sections:
                pool = by_section[section]
                if pool:
                    picked.append(pool.pop(self.random.randrange(len(pool))))
                    exhausted = False
                    if len(picked) == n:
                        break
        return picked

    # -- generation --------------------------------------------------------
    def _ask(self, prompt, source_text, image=None):
        full = f"{prompt}\nSOURCE:\n{source_text[:MAX_SOURCE_CHARS]}\n"
        return parse_fields(self.backend.generate(full, image=image))

    def _make_mcq(self, chunk):
        got = self._ask(MCQ_PROMPT, chunk.text)
        question = got.get("QUESTION", "").strip()
        options = [got.get(k, "").strip() for k in ("A", "B", "C", "D")]
        correct = got.get("CORRECT", "").strip().upper()[:1]

        # Reject rather than repair: an MCQ missing options or with a correct
        # letter that points at nothing is not salvageable, and a broken
        # question in a quiz is worse than one fewer question.
        if not question or not all(options) or correct not in "ABCD":
            return "missing question, option or CORRECT letter"
        if not mcq_options_valid(question, options):
            return "option set invalid (duplicate, echo of question, or yes/no)"
        return QuizItem(
            kind="mcq",
            question=question,
            answer=options["ABCD".index(correct)],
            options=options,
            difficulty=clean_difficulty(got.get("DIFFICULTY")),
            chapter_number=chunk.chapter_number,
            chapter_title=chunk.chapter_title,
            source_type="text",
            source_citation=chunk.citation,
            source_section=chunk.section,
        )

    def _make_short(self, chunk):
        got = self._ask(SHORT_PROMPT, chunk.text)
        question, answer = got.get("QUESTION", "").strip(), got.get("ANSWER", "").strip()
        if not question or not answer:
            return "missing QUESTION or ANSWER field"
        return QuizItem(
            kind="short_answer", question=question, answer=answer,
            difficulty=clean_difficulty(got.get("DIFFICULTY")),
            chapter_number=chunk.chapter_number, chapter_title=chunk.chapter_title,
            source_type="text", source_citation=chunk.citation,
            source_section=chunk.section,
        )

    def _make_flashcard(self, chunk):
        got = self._ask(FLASHCARD_PROMPT, chunk.text)
        front, back = got.get("FRONT", "").strip(), got.get("BACK", "").strip()
        if not front or not back:
            return "missing FRONT or BACK field"
        return QuizItem(
            kind="flashcard", question=front, answer=back,
            difficulty=clean_difficulty(got.get("DIFFICULTY")),
            chapter_number=chunk.chapter_number, chapter_title=chunk.chapter_title,
            source_type="text", source_citation=chunk.citation,
            source_section=chunk.section,
        )

    def _make_diagram(self, chunk):
        """Point 19. The figure itself is passed to the vision model -- a
        question written from the caption alone would not be a diagram
        question."""
        image = self._load_image(chunk)
        if image is None:
            return "figure file missing or unreadable"
        got = self._ask(DIAGRAM_PROMPT, chunk.text, image=image)
        question, answer = got.get("QUESTION", "").strip(), got.get("ANSWER", "").strip()
        if not question or not answer:
            return None
        return QuizItem(
            kind="short_answer", question=question, answer=answer,
            difficulty=clean_difficulty(got.get("DIFFICULTY")),
            chapter_number=chunk.chapter_number, chapter_title=chunk.chapter_title,
            source_type="figure", source_citation=chunk.citation,
            source_section=chunk.section, image_path=chunk.image_path,
        )

    def _load_image(self, chunk):
        if not chunk.image_path:
            return None
        path = PROJECT_ROOT / Path(chunk.image_path.replace("\\", "/"))
        if not path.exists():
            return None
        try:
            with Image.open(path) as img:
                return img.convert("RGB")
        except Exception:
            return None

    def generate(self, chapter, n_mcq=3, n_short=3, n_flashcards=3, n_diagram=2,
                 verbose=True, filter_sources=True):
        text_chunks = self.chapter_chunks(chapter, "text")
        image_chunks = self.chapter_chunks(chapter, "image")

        # Point 18 quality gate. Text sources only -- figure "sources" are the
        # image itself plus a caption, which this prose test does not apply to.
        if filter_sources:
            kept, rejected = [], []
            for chunk in text_chunks:
                ok, reason = source_quality(chunk.text)
                (kept if ok else rejected).append((chunk, reason))
            if verbose:
                print(f"source filter: kept {len(kept)} of {len(text_chunks)} "
                      f"text chunk(s)")
                for chunk, reason in rejected[:6]:
                    print(f"  skipped [{(chunk.section or '')[:26]}]: {reason}")
                if len(rejected) > 6:
                    print(f"  ... and {len(rejected) - 6} more")
            if kept:
                text_chunks = [c for c, _ in kept]
            elif verbose:
                print("  all chunks rejected -- falling back to unfiltered sources")

        if not text_chunks and not image_chunks:
            raise SystemExit(
                f"No indexed content for chapter {chapter}. "
                f"Run build_vector_store.py, and check the chapter number."
            )

        if verbose:
            print(f"chapter {chapter}: {len(text_chunks)} text chunk(s), "
                  f"{len(image_chunks)} non-decorative figure(s)")

        plan = [
            ("mcq", n_mcq, text_chunks, self._make_mcq),
            ("short_answer", n_short, text_chunks, self._make_short),
            ("flashcard", n_flashcards, text_chunks, self._make_flashcard),
            ("diagram", n_diagram, image_chunks, self._make_diagram),
        ]

        items, failures = [], []
        for label, count, pool, build in plan:
            if count <= 0:
                continue
            if not pool:
                failures.append(f"{label}: no {'figures' if label == 'diagram' else 'text'} available")
                continue
            # Over-sample so rejected items can be replaced without a second pass.
            for chunk in self.spread_over_sections(pool, min(len(pool), count * 2)):
                if sum(1 for i in items if _bucket(i) == label) >= count:
                    break
                item = build(chunk)
                # Builders return a QuizItem, or a string explaining the
                # rejection. Distinguishing the two matters: "unparseable" and
                # "parsed but the options were duplicates" are different
                # problems, and conflating them hides which one is happening.
                if isinstance(item, QuizItem):
                    items.append(item)
                    if verbose:
                        print(f"  [{label}] {item.question[:64]}")
                else:
                    why = item if isinstance(item, str) else "unparseable reply"
                    failures.append(f"{label}: {why} [{chunk.citation}]")

        if verbose and failures:
            print(f"\n{len(failures)} item(s) dropped:")
            for reason in failures[:8]:
                print(f"  - {reason}")
        return items, failures


def _bucket(item):
    """Diagram items are short-answer by kind but tracked separately, since
    point 19 counts them as their own category."""
    if item.source_type == "figure":
        return "diagram"
    return item.kind


def main():
    parser = argparse.ArgumentParser(description="Generate a quiz for one chapter.")
    parser.add_argument("--chapter", type=int, required=True)
    parser.add_argument("--mcq", type=int, default=3)
    parser.add_argument("--short", type=int, default=3)
    parser.add_argument("--flashcards", type=int, default=3)
    parser.add_argument("--diagram", type=int, default=2)
    parser.add_argument("--backend", default="qwen2-vl")
    parser.add_argument("--seed", type=int, help="fixed sampling for reproducible sets")
    parser.add_argument("--out", help="write JSON here (default results/quiz_ch<N>.json)")
    parser.add_argument("--no-source-filter", action="store_true",
                        help="skip the source-quality gate (reproduces the "
                             "unfiltered baseline)")
    args = parser.parse_args()

    from answer import BACKENDS
    generator = QuizGenerator(backend=BACKENDS[args.backend](), seed=args.seed)
    items, failures = generator.generate(
        args.chapter, args.mcq, args.short, args.flashcards, args.diagram,
        filter_sources=not args.no_source_filter,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else RESULTS_DIR / f"quiz_ch{args.chapter}.json"
    payload = {
        "chapter_number": args.chapter,
        "generator_model": getattr(generator.backend, "model_id", "unknown"),
        "counts": {k: sum(1 for i in items if _bucket(i) == k)
                   for k in ("mcq", "short_answer", "flashcard", "diagram")},
        "dropped": len(failures),
        "items": [i.to_dict() for i in items],
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{len(items)} item(s) -> {out_path}")
    print(f"counts: {payload['counts']}")


if __name__ == "__main__":
    main()
