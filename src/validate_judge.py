"""
Phase 6, Point 24: validate the LLM judge against human ratings.

The plan requires rating ~50 answers by hand and reporting the correlation with
the judge. If it is low, human ratings become primary and judge scores secondary
-- and that has to be stated explicitly rather than quietly dropped.

    python src/validate_judge.py --export --judged results/judged.jsonl --n 50
    #  ... rate them in eval_set/human_rating_sheet.md ...
    python src/validate_judge.py --import
    python src/validate_judge.py --correlate

THE RATING SHEET IS BLIND, ON PURPOSE
-------------------------------------
It shows the question, the retrieved context and the system answer -- never the
judge's scores. Anchoring is not a hypothetical risk here: a rater who can see
"factual correctness: 4" will drift toward 4, and the correlation then measures
how persuasive the judge's number was, not whether the judge was right. A
correlation computed against anchored ratings would look strong and mean nothing,
which is worse than not running the validation at all.

The sheet also carries the same rubrics the judge used, so both sides are scoring
the same construct on the same 1-5 scale.
"""

import argparse
import json
import math
import random
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
SHEET = PROJECT_ROOT / "eval_set" / "human_rating_sheet.md"
HUMAN_FILE = PROJECT_ROOT / "eval_set" / "human_ratings.jsonl"

ITEM_MARKER = re.compile(r"^<!--\s*rate:\s*(\S+)\s*-->\s*$")
SCORE_LINE = re.compile(r"^([A-Z_]+):\s*(.*)$")

# Correlation below this is the plan's "low" case: human ratings become primary.
LOW_CORRELATION = 0.5


def load_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def pearson(xs, ys):
    """Plain Pearson r. Implemented here rather than pulling in scipy for one
    formula; also returns None rather than NaN when a series has no variance,
    which happens easily on a 1-5 scale with few items."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def spearman(xs, ys):
    """Rank correlation -- more appropriate than Pearson for ordinal rubric
    scores, and reported alongside it."""
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            average = (i + j) / 2 + 1
            for k in range(i, j + 1):
                out[order[k]] = average
            i = j + 1
        return out
    return pearson(ranks(xs), ranks(ys))


def exact_agreement(xs, ys):
    return sum(1 for x, y in zip(xs, ys) if x == y) / len(xs) if xs else 0.0


def within_one(xs, ys):
    return sum(1 for x, y in zip(xs, ys) if abs(x - y) <= 1) / len(xs) if xs else 0.0


def export(args):
    from judge import RUBRICS

    # Rate from raw answers when no judge run exists yet. Human rating is blind
    # to judge scores anyway, so making it wait on the judge would serialise two
    # tasks that are independent -- and the judge here is blocked on an API key.
    source = args.answers or args.judged
    records = load_jsonl(source)
    if not records:
        raise SystemExit(
            f"No records at {source}. Pass --answers results/answers_v2.jsonl "
            f"to rate before a judge run, or --judged once the judge has run.")

    if args.answers:
        scorable = records
    else:
        # Only items the judge actually scored can be correlated against.
        scorable = [j for j in records
                    if any(s.get("score") is not None for s in j.get("scores", []))]
        if not scorable:
            raise SystemExit(
                "No judged item carries a score. Author some gold answers first, "
                "or accept a two-dimension validation.")

    rng = random.Random(args.seed)
    sample = rng.sample(scorable, min(args.n, len(scorable)))

    lines = [
        "# Human rating sheet (Phase 6, point 24)",
        "",
        "Rate each answer 1-5 on every dimension, using the rubrics below.",
        "**The judge's scores are deliberately not shown** — seeing them would",
        "anchor your ratings and the correlation would then measure persuasion",
        "rather than agreement.",
        "",
        "Leave a score blank if you cannot judge it; blanks are skipped, not",
        "counted as disagreement.",
        "",
        "## Rubrics",
        "",
    ]
    for rubric in RUBRICS:
        lines.append(f"**{rubric.label}** — {rubric.question}")
        for score in sorted(rubric.anchors, reverse=True):
            lines.append(f"- {score} = {rubric.anchors[score]}")
        lines.append("")

    lines += [f"Items to rate: **{len(sample)}**", ""]

    for n, item in enumerate(sample, 1):
        lines += ["---", "", f"### {n}. `{item['item_id']}`  ({item.get('track','text')} track)", ""]
        lines += [f"**Question:** {item.get('question','')}", ""]
        if item.get("gold_answer"):
            lines += [f"**Reference answer:** {item['gold_answer']}", ""]
        context = item.get("context") or []
        if context:
            lines += ["<details><summary>Retrieved context</summary>", ""]
            lines += [f"- {c[:400]}" for c in context[:4]]
            lines += ["", "</details>", ""]
        lines += ["**System answer:**", "", f"> {item.get('system_answer','').strip()}", ""]
        lines += ["```", f"<!-- rate: {item['item_id']} -->"]
        for rubric in RUBRICS:
            lines.append(f"{rubric.key.upper()}: ")
        lines += ["NOTES: ", "```", ""]

    SHEET.parent.mkdir(parents=True, exist_ok=True)
    SHEET.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {len(sample)} item(s) to rate -> {SHEET}")
    print("Rate them, then: python src/validate_judge.py --import")


def do_import(args):
    from judge import RUBRICS

    if not SHEET.exists():
        raise SystemExit(f"No rating sheet at {SHEET} -- run --export first.")

    text = SHEET.read_text(encoding="utf-8")
    keys = {r.key.upper() for r in RUBRICS}
    ratings, current = [], None

    for line in text.splitlines():
        marker = ITEM_MARKER.match(line.strip())
        if marker:
            current = {"item_id": marker.group(1), "scores": {}, "notes": ""}
            ratings.append(current)
            continue
        if current is None:
            continue
        match = SCORE_LINE.match(line.strip())
        if not match:
            continue
        field, value = match.group(1), match.group(2).strip()
        if field == "NOTES":
            current["notes"] = value
        elif field in keys:
            digit = re.search(r"[1-5]", value)
            if digit:
                current["scores"][field.lower()] = int(digit.group())

    rated = [r for r in ratings if r["scores"]]
    HUMAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    with HUMAN_FILE.open("w", encoding="utf-8") as f:
        for record in rated:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    blank = len(ratings) - len(rated)
    print(f"imported {len(rated)} rated item(s) -> {HUMAN_FILE}"
          + (f"  ({blank} left blank)" if blank else ""))


MODEL_RATINGS_FILE = PROJECT_ROOT / "eval_set" / "model_ratings.jsonl"


def correlate(args):
    from judge import RUBRICS

    # Which rater set is being compared is decided here and stated in the output.
    # A model rating a model is inter-model agreement, NOT the human validation
    # point 24 requires -- reporting one as the other would claim a validation
    # that never happened, so the distinction is enforced rather than trusted.
    if args.model_raters:
        raters = {r["item_id"]: r for r in load_jsonl(MODEL_RATINGS_FILE)}
        rater_label = "SECOND MODEL RATER"
        is_human = False
        if not raters:
            raise SystemExit(f"No model ratings at {MODEL_RATINGS_FILE}.")
    else:
        raters = {r["item_id"]: r for r in load_jsonl(HUMAN_FILE)}
        rater_label = "HUMAN"
        is_human = True
        if not raters:
            raise SystemExit(
                f"No human ratings at {HUMAN_FILE} -- run --export/--import first.\n"
                f"(--model-raters runs the inter-model agreement study instead, "
                f"which does NOT satisfy point 24.)")

    humans = raters
    judged = {j["item_id"]: j for j in load_jsonl(args.judged)}

    print("=" * 72)
    if is_human:
        print("POINT 24: judge validated against HUMAN ratings")
    else:
        print("INTER-MODEL AGREEMENT — NOT point 24, NOT human validation.")
        print("Both sides of this comparison are model output. It measures whether")
        print("two models agree, which says nothing about whether either is right.")
        print("Point 24 remains outstanding until a human rates these answers.")
    print("=" * 72)

    overlap = sorted(set(humans) & set(judged))
    print(f"items rated by both {rater_label.lower()} and judge: {len(overlap)}")
    if len(overlap) < 3:
        raise SystemExit("Need at least 3 overlapping items to correlate.")

    print(f"\n{'dimension':26} {'n':>3} {'pearson':>8} {'spearman':>9} "
          f"{'exact':>7} {'±1':>7}")
    weakest = None

    for rubric in RUBRICS:
        pairs = []
        for item_id in overlap:
            human = humans[item_id]["scores"].get(rubric.key)
            judge_scores = {s["dimension"]: s["score"]
                            for s in judged[item_id].get("scores", [])}
            machine = judge_scores.get(rubric.key)
            if human is not None and machine is not None:
                pairs.append((human, machine))

        if len(pairs) < 3:
            print(f"{rubric.label:26} {len(pairs):>3}   "
                  f"(too few scored pairs to correlate)")
            continue

        xs, ys = zip(*pairs)
        r_p, r_s = pearson(list(xs), list(ys)), spearman(list(xs), list(ys))
        fmt = lambda v: f"{v:8.2f}" if v is not None else "     n/a"
        print(f"{rubric.label:26} {len(pairs):>3} {fmt(r_p)} {fmt(r_s)[1:]:>9} "
              f"{exact_agreement(xs, ys):7.0%} {within_one(xs, ys):7.0%}")
        if r_s is not None and (weakest is None or r_s < weakest[1]):
            weakest = (rubric.label, r_s)

    print()
    if weakest and weakest[1] < LOW_CORRELATION:
        print(f"LOW CORRELATION on '{weakest[0]}' (rho={weakest[1]:.2f}).")
        print("Per the plan: human ratings become the primary measure and judge")
        print("scores secondary, and the write-up must state this explicitly.")
    elif weakest:
        print(f"Weakest dimension: '{weakest[0]}' (rho={weakest[1]:.2f}) — above the "
              f"{LOW_CORRELATION} threshold, so judge scores may be reported as primary.")


def main():
    parser = argparse.ArgumentParser(description="Validate the judge against humans (point 24).")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--import", dest="do_import", action="store_true")
    parser.add_argument("--correlate", action="store_true")
    parser.add_argument("--judged", default=str(RESULTS_DIR / "judged.jsonl"))
    parser.add_argument("--answers", help="rate from raw answers before a judge run exists")
    parser.add_argument("--model-raters", action="store_true",
                        help="compare judge against the SECOND MODEL rater "
                             "(inter-model agreement; does NOT satisfy point 24)")
    parser.add_argument("--n", type=int, default=20, help="how many answers to rate")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    if args.export:
        export(args)
    elif args.do_import:
        do_import(args)
    elif args.correlate:
        correlate(args)
    else:
        parser.error("pass --export, --import or --correlate")


if __name__ == "__main__":
    main()
