"""
Phase 4, Points 16-17: the "stay-in-syllabus" guardrail.

  16  Detect out-of-scope questions: if nothing is retrieved above a similarity
      threshold, treat the question as out of scope.
  17  Decline gracefully instead of hallucinating an answer.

The threshold is measured, not guessed. `--calibrate` scores the labelled probe
set in eval_set/scope_probes.json and reports the separation, so the default can
be re-derived whenever the corpus changes:

    python src/guardrail.py --calibrate

CORRECTION -- the original calibration was optimistic
-----------------------------------------------------
The first probe set gave a clean separation (in-corpus max 0.986, off-syllabus
min 1.141) and this module claimed a threshold could separate them perfectly.
**That was an artifact of an unrepresentative probe set**, which contained only
self-contained questions ("what is a habitat?").

Running the benchmark over questions harvested from the textbook itself showed a
**19% false-refusal rate (6 of 32)**. The refused ones are real NCERT exercise
questions that refer to a case study character or to properties listed elsewhere
on the page -- "Why did the doctor give calcium tablets to Gourav?" (1.315). The
question text carries almost no science keywords, so it embeds poorly against
content chunks no matter how good retrieval is.

Measured on all 12 chapters:

    in-corpus, self-contained   0.266 - 0.986
    in-corpus, narrative style  up to 1.315   <- was missing from the first probes
    off-syllabus                from 1.106

The last two **overlap**, so no single distance threshold separates them. Raising
the threshold to 1.35 stops all false refusals but then accepts off-syllabus
questions such as "write a poem about the sea" (1.106).

This is the measured justification for the plan's *optional* second-stage
LLM/classifier check, which this module previously argued against on the grounds
that the threshold already separated the groups. That argument no longer holds.
`DEFAULT_THRESHOLD` is left at 1.05 -- for a children's tutor, wrongly declining
is safer than confidently answering off-syllabus -- but the 19% false-refusal
cost is real and must be reported, not hidden.

One finding shapes the decline wording. A third probe group -- genuine Class-6
science that lives in chapters we have NOT ingested -- straddles the boundary
(0.915 for the digestive system, 1.388 for the water cycle). A distance
threshold cannot separate "not in my chapters" from "not in your syllabus", so
the refusal must not claim the question is off-syllabus: for the water cycle
that is simply untrue. The message names the chapters actually covered instead,
which is accurate today and stays accurate once more chapters are ingested.

No second-stage LLM classifier is implemented **yet**, but it is now warranted
rather than optional: the groups overlap, so a distance threshold alone cannot do
this job. A classifier would only need to run in the overlap band (roughly
1.05-1.35), keeping the cost off the clear-cut majority of questions.
"""

import argparse
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROBE_FILE = PROJECT_ROOT / "eval_set" / "scope_probes.json"

# Midpoint of the measured gap between in-corpus (max 0.986) and off-syllabus
# (min 1.141). Re-derive with --calibrate after changing the corpus or embedder.
DEFAULT_THRESHOLD = 1.05

# --------------------------------------------------------------------------
# Stage 2: the overlap band.
#
# Distance alone cannot separate narrative in-corpus questions (1.165-1.385)
# from off-syllabus ones (1.106+). Inside the band a second signal decides;
# outside it, distance is trusted and no extra work is done.
#
# BAND_UPPER is set just above the highest observed in-corpus narrative distance
# (1.385), so a question worse than that is treated as out of scope outright.
# --------------------------------------------------------------------------
BAND_UPPER = 1.40

# Fraction of a question's content words that must appear in the corpus.
# Measured over the probe set:
#   in_corpus            0.75 - 1.00
#   in_corpus_narrative  0.88 - 1.00   <- the group distance gets wrong
#   off_syllabus         0.00 - 1.00   (median 0.50)
# 0.85 keeps every in-corpus narrative question while rejecting most
# off-syllabus ones. It does NOT catch all of them -- "write a poem about the
# sea" and "what is electricity?" score 1.00 because their words do occur in a
# science textbook. Those are what the optional LLM stage is for.
LEXICAL_MIN = 0.85

# Words that carry no topic information, so they must not inflate the overlap
# score. Includes exercise-instruction verbs ("name", "list", "state"), which
# appear in almost every textbook question.
_STOPWORDS = frozenset("""
a an the of and or to in on for is are was were be been being it its this that as
at from we you they he she has have had do does did not but if then so than there
their them these those which who what when where why how can will would could may
might should i me my your his her about with by into over under between each other
some any all more most very just also only
name list state define describe explain write give group classify identify discuss
compare find suggest calculate draw complete arrange match choose given below
following tell me
""".split())


def content_words(text):
    """Topic-bearing words only, lowercased."""
    return {w for w in re.findall(r"[a-z]+", (text or "").lower())
            if w not in _STOPWORDS and len(w) > 2}


TEXT_DIR = PROJECT_ROOT / "data" / "extracted_text"
IMAGE_DIR = PROJECT_ROOT / "data" / "extracted_images"


def build_corpus_vocabulary(retriever=None):
    """Content words appearing anywhere in the textbook.

    Built from the extracted chunks and figure captions, NOT from the index --
    the two answer different questions and must not be conflated:

      * the index answers "what may be cited as evidence?", and deliberately
        excludes exercise sections to avoid eval-question contamination;
      * this vocabulary answers "does this question's terminology occur in the
        textbook at all?", for which exercise sections are perfectly valid.

    Conflating them broke the lexical gate: sourcing vocabulary from the index
    dropped "Gourav" and "tablets" (they appear only in an exercise), so the
    question the gate exists to rescue scored 0.50 instead of 1.00 and was
    refused anyway. Falls back to the index if the extract files are missing.
    """
    vocabulary = set()

    chunk_file = TEXT_DIR / "science_chunks.jsonl"
    if chunk_file.exists():
        with chunk_file.open(encoding="utf-8") as f:
            for line in f:
                try:
                    vocabulary |= content_words(json.loads(line).get("text", ""))
                except ValueError:
                    continue

    image_file = IMAGE_DIR / "science_images.jsonl"
    if image_file.exists():
        with image_file.open(encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                vocabulary |= content_words(record.get("caption") or "")
                vocabulary |= content_words(record.get("description") or "")

    if not vocabulary and retriever is not None:
        for document in retriever.collection.get(include=["documents"])["documents"]:
            vocabulary |= content_words(document)

    return vocabulary


def lexical_overlap(question, vocabulary):
    """Fraction of the question's content words that occur in the corpus.

    This catches what embedding distance misses. "Why did the doctor give calcium
    tablets to Gourav?" embeds poorly because most of it is narrative, but every
    content word ("doctor", "calcium", "tablets") is in the textbook -- whereas
    "sourdough", "quantum" and "python" are not.
    """
    words = content_words(question)
    if not words:
        return 0.0
    return len(words & vocabulary) / len(words)

# Distances within this band of the threshold are near the decision boundary.
# Not used to change the outcome -- surfaced so borderline calls are auditable
# rather than looking as confident as a clear-cut one.
BORDERLINE_BAND = 0.08


@dataclass
class ScopeDecision:
    in_scope: bool
    best_distance: Optional[float]
    threshold: float
    reason: str
    stage: str = "distance"          # distance | lexical | classifier
    lexical_score: Optional[float] = None

    @property
    def borderline(self):
        if self.best_distance is None:
            return False
        return abs(self.best_distance - self.threshold) <= BORDERLINE_BAND


def check_scope(chunks, threshold=DEFAULT_THRESHOLD, question=None,
                vocabulary=None, classifier=None, band_upper=BAND_UPPER):
    """Two-stage scope check.

    Stage 1 -- distance. Below `threshold` the question is clearly answerable;
    above `band_upper` it is clearly not. Most questions end here, so the extra
    work costs nothing for them.

    Stage 2 -- only inside the band, where distance is known to be unreliable
    (in-corpus narrative questions and off-syllabus questions overlap there).
    A lexical-overlap gate rejects questions whose vocabulary is not in the
    textbook at all; whatever survives goes to `classifier` if one is supplied,
    and is otherwise accepted with the stage recorded as "lexical" so the weaker
    evidence is visible in the output.

    Judged on the single best distance. Requiring several close chunks was
    considered and rejected: a legitimate question can be answered by exactly one
    figure caption or one short paragraph.

    Backwards compatible: called with only `chunks` it behaves as a plain
    single-threshold check, which is what the earlier calibration measured.
    """
    if not chunks:
        return ScopeDecision(False, None, threshold, "retrieval returned nothing")

    best = min(c.distance for c in chunks)

    if best <= threshold:
        return ScopeDecision(
            True, best, threshold,
            f"closest evidence {best:.3f} within threshold {threshold:.3f}",
        )

    # Stage 2 is only possible with the question text and a vocabulary.
    can_stage_2 = question is not None and vocabulary is not None
    if not can_stage_2 or best > band_upper:
        detail = (f"closest evidence {best:.3f} is beyond threshold {threshold:.3f}"
                  if not can_stage_2 else
                  f"closest evidence {best:.3f} is beyond the overlap band "
                  f"({band_upper:.2f})")
        return ScopeDecision(False, best, threshold, detail)

    overlap = lexical_overlap(question, vocabulary)

    if overlap < LEXICAL_MIN:
        return ScopeDecision(
            False, best, threshold,
            f"in overlap band ({best:.3f}) but only {overlap:.0%} of the "
            f"question's words appear in the textbook",
            stage="lexical", lexical_score=overlap,
        )

    if classifier is not None:
        verdict, why = classifier(question, chunks)
        return ScopeDecision(
            bool(verdict), best, threshold,
            f"in overlap band ({best:.3f}), {overlap:.0%} lexical match; "
            f"classifier says {'in' if verdict else 'out'} of scope: {why}",
            stage="classifier", lexical_score=overlap,
        )

    return ScopeDecision(
        True, best, threshold,
        f"in overlap band ({best:.3f}) but {overlap:.0%} of the question's words "
        f"appear in the textbook; accepted on lexical evidence (no classifier)",
        stage="lexical", lexical_score=overlap,
    )


def make_llm_classifier(backend):
    """Optional stage-3 check for questions that survive the lexical gate.

    Needed because lexical overlap has known false positives: "write a poem about
    the sea" and "what is electricity?" both score 100% -- those words do occur in
    a science textbook -- yet neither is answerable from it. Deciding that requires
    reading the question, not counting its words.

    Runs only inside the overlap band on lexically-plausible questions, which was
    ~20% of the probe set, so the cost stays off the clear-cut majority.
    """
    def classify(question, chunks):
        context = "\n".join(f"- {c.text[:240]}" for c in chunks[:3])
        prompt = (
            "A Class 6 science tutor can only answer from its textbook. Below is "
            "the closest material it found for a question.\n\n"
            f"QUESTION: {question}\n\n"
            f"CLOSEST TEXTBOOK MATERIAL:\n{context}\n\n"
            "Can this question be answered from that material? Answer NO if the "
            "question is about a different subject, or asks for something a "
            "science textbook does not contain (a poem, news, personal advice), "
            "even if some words happen to match.\n"
            "Reply in exactly this format:\n"
            "ANSWERABLE: <YES or NO>\n"
            "WHY: <one short sentence>"
        )
        raw = backend.generate(prompt, max_new_tokens=120)
        verdict = re.search(r"ANSWERABLE:\s*(YES|NO)", raw or "", re.I)
        why = re.search(r"WHY:\s*(.+)", raw or "", re.I)
        # An unparseable reply is treated as out of scope: for a children's tutor,
        # failing closed is safer than answering on a reply we could not read.
        if not verdict:
            return False, "classifier reply unparseable; failing closed"
        return verdict.group(1).upper() == "YES", (why.group(1).strip() if why else "")

    return classify


def covered_chapters(retriever):
    """Chapters actually present in the index, for the decline message. Derived
    from the store rather than the manifest so it reflects what is really
    searchable."""
    got = retriever.collection.get(include=["metadatas"])
    seen = {}
    for meta in got["metadatas"]:
        num = meta.get("chapter_number")
        if num and num not in seen:
            seen[num] = meta.get("chapter_title", "")
    return [(n, seen[n]) for n in sorted(seen)]


def decline_message(chapters=None):
    """Point 17. Written for an 11-year-old: no blame, no jargon, and a concrete
    next step. Deliberately does NOT say "outside your syllabus" -- see the
    module docstring; for a chapter we simply have not loaded, that is false."""
    lines = [
        "I could not find an answer to that in the chapters I have, so I do not "
        "want to guess and tell you something wrong."
    ]
    if chapters:
        lines.append("")
        lines.append("Right now I can help with these chapters:")
        for num, title in chapters:
            lines.append(f"  {num}. {title}")
        lines.append("")
        lines.append("Try asking me something from one of those, and if your "
                     "question is from a different chapter, your teacher or "
                     "textbook will have it.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate(threshold=DEFAULT_THRESHOLD, k=3, two_stage=True):
    """Score the labelled probes and report separation plus per-label accuracy.

    Reports the three groups separately because they mean different things:
    in_corpus should be accepted, off_syllabus should be refused, and
    in_syllabus_out_of_corpus has no single right answer -- refusing is safe,
    accepting risks answering from loosely-related chapters.
    """
    from retrieve import Retriever

    probes = json.loads(PROBE_FILE.read_text(encoding="utf-8"))
    retriever = Retriever()

    vocabulary = build_corpus_vocabulary(retriever) if two_stage else None
    if two_stage:
        print(f"stage 2 enabled: corpus vocabulary {len(vocabulary)} content words, "
              f"band {threshold:.2f}-{BAND_UPPER:.2f}, lexical min {LEXICAL_MIN:.0%}")

    scored = {}
    for label, questions in probes.items():
        if label.startswith("_"):
            continue
        rows = []
        for question in questions:
            chunks = retriever.retrieve(question, k=k)
            decision = check_scope(
                chunks, threshold,
                question=question if two_stage else None,
                vocabulary=vocabulary,
            )
            rows.append((decision.best_distance or 9.99, question, decision))
        scored[label] = sorted(rows, key=lambda r: r[0])

    print(f"threshold = {threshold:.3f}   (band +/-{BORDERLINE_BAND})\n")
    for label, rows in scored.items():
        distances = [d for d, _, _ in rows]
        accepted = sum(1 for _, _, d in rows if d.in_scope)
        print(f"=== {label}  n={len(rows)}  accepted={accepted}  "
              f"refused={len(rows) - accepted}")
        print(f"    min={min(distances):.3f}  "
              f"median={statistics.median(distances):.3f}  max={max(distances):.3f}")
        for dist, question, decision in rows:
            mark = "ACCEPT" if decision.in_scope else "REFUSE"
            stage = "" if decision.stage == "distance" else f" via {decision.stage}"
            lex = ("" if decision.lexical_score is None
                   else f" lex={decision.lexical_score:.2f}")
            print(f"      {mark}  {dist:.3f}  {question[:44]:46}{stage}{lex}")
        print()

    # Every in-corpus group belongs on the "should be accepted" side. Reporting
    # only the self-contained group is what produced the original false claim of
    # clean separation: the narrative-style questions were simply absent.
    in_rows = [row for label, rows in scored.items()
               if label.startswith("in_corpus") for row in rows]
    off_rows = scored.get("off_syllabus", [])

    if in_rows and off_rows:
        in_max = max(d for d, _, _ in in_rows)
        off_min = min(d for d, _, _ in off_rows)
        accepted = sum(1 for _, _, d in in_rows if d.in_scope)
        rejected = sum(1 for _, _, d in off_rows if not d.in_scope)

        print("=== summary (all in-corpus groups combined)")
        print(f"    in-corpus accepted   : {accepted}/{len(in_rows)} "
              f"({accepted / len(in_rows):.0%})")
        print(f"    false-refusal rate   : "
              f"{(len(in_rows) - accepted) / len(in_rows):.0%}")
        print(f"    off-syllabus refused : {rejected}/{len(off_rows)} "
              f"({rejected / len(off_rows):.0%})")

        if off_min > in_max:
            print(f"    separable: any threshold in ({in_max:.3f}, {off_min:.3f})")
        else:
            print(f"    NOT SEPARABLE: in-corpus reaches {in_max:.3f} while "
                  f"off-syllabus starts at {off_min:.3f}")
            print(f"    overlap band {off_min:.3f}-{in_max:.3f} -- no single "
                  f"threshold can be correct for both groups.")
            print(f"    Raising the threshold to clear the false refusals would "
                  f"accept off-syllabus questions in that band.")
            print(f"    This is where the plan's optional LLM/classifier stage "
                  f"becomes necessary.")


def main():
    parser = argparse.ArgumentParser(description="Syllabus guardrail (Phase 4).")
    parser.add_argument("--calibrate", action="store_true",
                        help="score eval_set/scope_probes.json and report separation")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--single-stage", action="store_true",
                        help="distance only, reproducing the original calibration")
    args = parser.parse_args()

    if args.calibrate:
        calibrate(args.threshold, args.k, two_stage=not args.single_stage)
        return

    from retrieve import Retriever
    retriever = Retriever()
    print(decline_message(covered_chapters(retriever)))


if __name__ == "__main__":
    main()
