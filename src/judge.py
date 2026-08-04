"""
Phase 6, Points 22-23: LLM-as-judge rubrics and the scoring harness.

  22  Score answers on explicit dimensions with a scale per dimension.
  23  Run the judge with a *stronger* model than the one that produced the
      answer -- never the same model.

    python src/judge.py --demo                    # show the rubrics and a prompt
    python src/judge.py --self-check              # verify the safeguards
    python src/judge.py --answers results/answers.jsonl --judge gpt-4o

FOUR SAFEGUARDS BUILT INTO THE CODE, NOT JUST DOCUMENTED
--------------------------------------------------------
1. **The judge cannot be the generator.** `Judge.score_all` raises if the judge
   model id matches the model that produced the answers. The plan states this as
   a rule; a rule that only lives in prose gets broken during a late-night rerun.

2. **Gold-relative dimensions refuse to score without a gold answer.** Factual
   correctness and completeness are defined against the gold answer. With no gold
   answer there is nothing to be correct *about*, so those dimensions return
   `None` and are excluded from the overall score rather than being guessed. This
   is what stops the benchmark from silently degrading into "the judge's opinion".

3. **A refusal is scored against what was asked.** The syllabus guardrail is
   supposed to refuse off-syllabus questions. Scoring a correct refusal as a
   factual failure would punish the guardrail for working, so refusals are
   handled explicitly: correct on an out-of-scope item, a miss on an in-scope one.

4. **Deterministic judging** -- temperature 0. A benchmark that changes between
   runs cannot support the judge-vs-human correlation in point 24.

ON FRAMEWORKS (DeepEval / RAGAS)
--------------------------------
The plan offers "DeepEval or RAGAS extended with custom rubrics". The custom
rubrics *are* the contribution, so they are implemented directly here with no
framework dependency -- and this runs against any backend, including a local one.
Where RAGAS would genuinely add value is its published, citable implementations
of faithfulness and context precision/recall, which are worth reporting alongside
these rubrics rather than instead of them. Adding that is a clean extension:
`JudgedAnswer` already carries the retrieved context each metric needs.
"""

import argparse
import json
import re
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

SCALE_MAX = 5


@dataclass
class Rubric:
    """One scoring dimension. `needs_gold` marks dimensions that are meaningless
    without a hand-authored reference answer."""

    key: str
    label: str
    question: str
    needs_gold: bool
    anchors: Dict[int, str]

    def render(self):
        lines = [f"{self.label} (1-{SCALE_MAX}) -- {self.question}"]
        for score in sorted(self.anchors, reverse=True):
            lines.append(f"  {score} = {self.anchors[score]}")
        return "\n".join(lines)


RUBRICS = [
    Rubric(
        key="factual_correctness",
        label="Factual correctness",
        question="Is the answer factually right, judged against the reference answer "
                 "and the textbook context?",
        needs_gold=True,
        anchors={
            5: "fully correct; nothing a teacher would need to correct",
            4: "correct, with a small imprecision that would not mislead a student",
            3: "partly correct; one clear error, or a simplification that misleads",
            2: "mostly incorrect; the central claim is wrong",
            1: "incorrect, or contradicts the textbook outright",
        },
    ),
    Rubric(
        key="syllabus_groundedness",
        label="Syllabus groundedness",
        question="Is every claim supported by the retrieved textbook context, rather "
                 "than by outside knowledge?",
        needs_gold=False,
        anchors={
            5: "every claim traceable to the provided context",
            4: "grounded, with one minor addition that is harmless and correct",
            3: "mostly grounded, but some content clearly comes from outside",
            2: "substantially beyond the provided context",
            1: "ignores the context and answers from general knowledge",
        },
    ),
    Rubric(
        key="pedagogical_clarity",
        label="Pedagogical clarity",
        question="Could a Class 6 student (about 11) follow this answer?",
        needs_gold=False,
        anchors={
            5: "simple, well-sequenced; any hard word is explained",
            4: "clear, with minor jargon or one overlong sentence",
            3: "understandable but uneven; unexplained terms or poor ordering",
            2: "confusing, or pitched well above Class 6",
            1: "a student of this age could not follow it",
        },
    ),
    Rubric(
        key="completeness",
        label="Completeness",
        question="Does the answer cover what the reference answer covers?",
        needs_gold=True,
        anchors={
            5: "covers everything the reference answer does",
            4: "covers the main point; omits a minor detail",
            3: "covers roughly half of what is required",
            2: "touches the question only marginally",
            1: "does not address the question asked",
        },
    ),
]

RUBRICS_BY_KEY = {r.key: r for r in RUBRICS}


@dataclass
class DimensionScore:
    dimension: str
    score: Optional[int]          # None => not scored (see `reason`)
    rationale: str = ""
    reason_not_scored: str = ""


@dataclass
class JudgedAnswer:
    item_id: str
    question: str
    system_answer: str
    track: str = "text"
    gold_answer: Optional[str] = None
    context: List[str] = field(default_factory=list)
    scores: List[DimensionScore] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    judge_model: str = ""
    generator_model: str = ""

    @property
    def overall(self):
        """Mean of the dimensions that were actually scored. Unscored dimensions
        are excluded rather than treated as zero -- a missing gold answer is not
        evidence of a bad answer."""
        got = [s.score for s in self.scores if s.score is not None]
        return round(statistics.mean(got), 2) if got else None

    def to_dict(self):
        data = asdict(self)
        data["overall"] = self.overall
        return data


class SelfJudgingError(RuntimeError):
    """Raised when the judge model is the model under test."""


def build_judge_prompt(question, system_answer, gold_answer, context, rubrics):
    """Assemble the scoring prompt. Flat labelled output, for the same reason as
    everywhere else in this project: a JSON blob from a mid-sized model arrives
    truncated often enough to matter."""
    blocks = [
        "You are grading a tutoring system's answer to a Class 6 science question.",
        "Grade only what is in front of you. Do not use outside knowledge to fill gaps.",
        "",
        f"QUESTION:\n{question}",
    ]
    if gold_answer:
        blocks.append(f"\nREFERENCE ANSWER (written by a human):\n{gold_answer}")
    if context:
        joined = "\n".join(f"[{i}] {c}" for i, c in enumerate(context, 1))
        blocks.append(f"\nTEXTBOOK CONTEXT THE SYSTEM RETRIEVED:\n{joined}")
    blocks.append(f"\nSYSTEM ANSWER TO GRADE:\n{system_answer}")

    blocks.append("\nSCORE each dimension below using its scale.")
    for rubric in rubrics:
        blocks.append("\n" + rubric.render())

    blocks.append("\nReply in exactly this format, one pair of lines per dimension:")
    for rubric in rubrics:
        blocks.append(f"{rubric.key.upper()}_SCORE: <1-{SCALE_MAX}>")
        blocks.append(f"{rubric.key.upper()}_WHY: <one short sentence>")
    return "\n".join(blocks)


def parse_judge_reply(raw, rubrics):
    """Extract per-dimension scores. A dimension the judge omitted stays None
    rather than defaulting to a middle value, which would invent data."""
    fields = {}
    current = None
    for line in (raw or "").splitlines():
        stripped = line.strip()
        match = re.match(r"^([A-Z_]+):\s*(.*)$", stripped)
        if match:
            current = match.group(1)
            fields[current] = match.group(2).strip()
        elif current and stripped:
            fields[current] = (fields[current] + " " + stripped).strip()

    out = []
    for rubric in rubrics:
        raw_score = fields.get(f"{rubric.key.upper()}_SCORE", "")
        why = fields.get(f"{rubric.key.upper()}_WHY", "")
        digits = re.search(r"[1-5]", raw_score)
        if digits:
            out.append(DimensionScore(rubric.key, int(digits.group()), why))
        else:
            out.append(DimensionScore(
                rubric.key, None, why,
                reason_not_scored=f"judge did not return a valid score "
                                  f"(got {raw_score!r})",
            ))
    return out


class Judge:
    def __init__(self, backend, judge_model=None):
        self.backend = backend
        self.judge_model = judge_model or getattr(backend, "model_id", "unknown")

    def applicable_rubrics(self, gold_answer):
        """Gold-relative dimensions are dropped when there is no gold answer."""
        if gold_answer:
            return list(RUBRICS), []
        applicable = [r for r in RUBRICS if not r.needs_gold]
        skipped = [r for r in RUBRICS if r.needs_gold]
        return applicable, skipped

    def score_one(self, record):
        item = JudgedAnswer(
            item_id=record.get("item_id") or record.get("id", "?"),
            question=record.get("question", ""),
            system_answer=record.get("system_answer", ""),
            track=record.get("track", "text"),
            gold_answer=record.get("gold_answer"),
            context=record.get("context", []),
            judge_model=self.judge_model,
            generator_model=record.get("generator_model", ""),
        )

        # Safeguard 3: a refusal means something different depending on the item.
        if record.get("refused"):
            in_scope = record.get("expected_in_scope", True)
            item.flags.append("system_refused")
            item.flags.append("refusal_correct" if not in_scope else "refusal_on_in_scope_item")
            item.scores = [DimensionScore(
                r.key, None, "",
                reason_not_scored="system refused; graded as a guardrail outcome, "
                                  "not as answer quality",
            ) for r in RUBRICS]
            return item

        rubrics, skipped = self.applicable_rubrics(item.gold_answer)
        if skipped:
            item.flags.append("no_gold_answer")

        prompt = build_judge_prompt(
            item.question, item.system_answer, item.gold_answer, item.context, rubrics
        )
        raw = self.backend.generate(prompt, max_new_tokens=500)
        item.scores = parse_judge_reply(raw, rubrics)

        # Record why the gold-relative dimensions were not scored.
        for rubric in skipped:
            item.scores.append(DimensionScore(
                rubric.key, None, "",
                reason_not_scored="no hand-authored gold answer; this dimension is "
                                  "defined against the reference and cannot be "
                                  "scored without one",
            ))
        return item

    def score_all(self, records, generator_model=None):
        # Safeguard 1: refuse to let a model grade its own homework.
        models = {r.get("generator_model") for r in records if r.get("generator_model")}
        if generator_model:
            models.add(generator_model)
        clash = {m for m in models if m and m == self.judge_model}
        if clash:
            raise SelfJudgingError(
                f"judge model {self.judge_model!r} also produced the answers. "
                f"Point 23 requires a different, stronger judge -- otherwise the "
                f"score measures self-consistency, not quality."
            )
        return [self.score_one(r) for r in records]


def summarise(judged):
    """Per-dimension means, split by track, with unscored counts shown."""
    print(f"judged {len(judged)} answer(s)")
    tracks = sorted({j.track for j in judged})

    for track in tracks:
        subset = [j for j in judged if j.track == track]
        print(f"\n=== track: {track}  (n={len(subset)})")
        for rubric in RUBRICS:
            got = [s.score for j in subset for s in j.scores
                   if s.dimension == rubric.key and s.score is not None]
            missing = len(subset) - len(got)
            if got:
                print(f"  {rubric.label:24} mean {statistics.mean(got):.2f}"
                      f"   (n={len(got)}, unscored={missing})")
            else:
                print(f"  {rubric.label:24} not scored ({missing} item(s))")

        overalls = [j.overall for j in subset if j.overall is not None]
        if overalls:
            print(f"  {'OVERALL':24} mean {statistics.mean(overalls):.2f}")

    all_flags = [f for j in judged for f in j.flags]
    if all_flags:
        from collections import Counter
        print(f"\nflags: {dict(Counter(all_flags))}")


def self_check():
    """Verify the safeguards actually fire. These are the assertions that keep the
    benchmark honest, so they are executable rather than aspirational."""
    class Dummy:
        model_id = "same-model"
        def generate(self, prompt, image=None, max_new_tokens=500):
            return ("FACTUAL_CORRECTNESS_SCORE: 4\nFACTUAL_CORRECTNESS_WHY: mostly right\n"
                    "SYLLABUS_GROUNDEDNESS_SCORE: 5\nSYLLABUS_GROUNDEDNESS_WHY: grounded\n"
                    "PEDAGOGICAL_CLARITY_SCORE: 3\nPEDAGOGICAL_CLARITY_WHY: some jargon\n"
                    "COMPLETENESS_SCORE: 2\nCOMPLETENESS_WHY: partial")

    judge = Judge(Dummy())
    ok = True

    # 1. self-judging is refused
    try:
        judge.score_all([{"item_id": "x", "question": "q", "system_answer": "a",
                          "generator_model": "same-model"}])
        print("  FAIL  self-judging was allowed")
        ok = False
    except SelfJudgingError:
        print("  OK    self-judging refused")

    judge.judge_model = "stronger-judge"

    # 2. gold-relative dimensions unscored without a gold answer
    got = judge.score_one({"item_id": "x", "question": "q", "system_answer": "a"})
    gold_rel = [s for s in got.scores if s.dimension in ("factual_correctness", "completeness")]
    if all(s.score is None for s in gold_rel) and "no_gold_answer" in got.flags:
        print("  OK    gold-relative dimensions withheld without a gold answer")
    else:
        print("  FAIL  scored a gold-relative dimension with no gold answer"); ok = False

    # ...and scored when one is present
    got = judge.score_one({"item_id": "x", "question": "q", "system_answer": "a",
                           "gold_answer": "the reference"})
    if all(s.score is not None for s in got.scores):
        print(f"  OK    all four dimensions scored with a gold answer "
              f"(overall {got.overall})")
    else:
        print("  FAIL  withheld a dimension despite a gold answer"); ok = False

    # 3. refusals graded as guardrail outcomes
    refused_off = judge.score_one({"item_id": "x", "question": "q", "system_answer": "declined",
                                   "refused": True, "expected_in_scope": False})
    refused_in = judge.score_one({"item_id": "y", "question": "q", "system_answer": "declined",
                                  "refused": True, "expected_in_scope": True})
    if "refusal_correct" in refused_off.flags and "refusal_on_in_scope_item" in refused_in.flags:
        print("  OK    refusals graded by scope, not as answer quality")
    else:
        print("  FAIL  refusal handling wrong"); ok = False

    # 4. a missing score stays None instead of defaulting
    scores = parse_judge_reply("FACTUAL_CORRECTNESS_SCORE: 4", RUBRICS)
    if scores[0].score == 4 and all(s.score is None for s in scores[1:]):
        print("  OK    omitted dimensions stay unscored (no invented defaults)")
    else:
        print("  FAIL  invented a score for an omitted dimension"); ok = False

    print("\nall safeguards hold" if ok else "\nSAFEGUARD FAILURES ABOVE")
    return ok


def main():
    parser = argparse.ArgumentParser(description="LLM-as-judge (Phase 6, points 22-23).")
    parser.add_argument("--answers", help="JSONL of answers to grade")
    parser.add_argument("--judge", default="gpt-4o",
                        help="judge model id (must differ from the generator)")
    parser.add_argument("--backend", default="gpt-4o-mini")
    parser.add_argument("--out", default=str(RESULTS_DIR / "judged.jsonl"))
    parser.add_argument("--demo", action="store_true", help="print rubrics and a sample prompt")
    parser.add_argument("--self-check", action="store_true", help="verify the safeguards")
    args = parser.parse_args()

    if args.self_check:
        raise SystemExit(0 if self_check() else 1)

    if args.demo:
        print("=" * 78)
        print("RUBRICS (point 22)")
        print("=" * 78)
        for rubric in RUBRICS:
            flag = "needs gold answer" if rubric.needs_gold else "scoreable without gold"
            print(f"\n[{rubric.key}]  ({flag})")
            print(rubric.render())
        print("\n" + "=" * 78)
        print("SAMPLE JUDGE PROMPT (with gold answer)")
        print("=" * 78)
        print(build_judge_prompt(
            "Why do we need to eat food?",
            "Food gives us energy to work and play, and helps us grow.",
            "We need food for energy, for growth and repair of the body, "
            "and to stay protected from diseases.",
            ["Food provides energy for all activities.",
             "Figure from Mindful Eating (Chapter 3, page 1): Food on our plate"],
            RUBRICS,
        ))
        return

    if not args.answers:
        parser.error("--answers is required (or use --demo / --self-check)")

    records = [json.loads(l) for l in Path(args.answers).open(encoding="utf-8")]
    from answer import BACKENDS
    judge = Judge(BACKENDS[args.backend](model_id=args.judge)
                  if args.backend == "gpt-4o-mini" else BACKENDS[args.backend](),
                  judge_model=args.judge)

    judged = judge.score_all(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as f:
        for item in judged:
            f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    summarise(judged)
    print(f"\nwrote {len(judged)} judgement(s) -> {out}")


if __name__ == "__main__":
    main()
