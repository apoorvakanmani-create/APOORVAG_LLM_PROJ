"""
Phase 6, Point 25: the benchmark results table.

Aggregates judged answers into the comparison the plan asks for -- primary system
versus upper-bound baseline, split into the text and diagram tracks -- and writes
a Markdown table for the write-up.

    python src/report.py --judged results/judged_qwen.jsonl results/judged_gpt.jsonl
    python src/report.py --judged results/judged.jsonl --out results/benchmark.md

WHAT IT REFUSES TO DO
---------------------
It does not average away unscored dimensions. With no gold answers, factual
correctness and completeness come back unscored, and this prints them as
"not scored (no gold answers)" rather than dropping them from the table or
folding the remaining two into a single headline number. A results table showing
one confident figure, built from half the rubric, is exactly how a benchmark ends
up overstating what it measured.

Track splitting is required, not cosmetic: the proposal's own risk section
predicts the diagram track will underperform, so a combined mean would hide the
finding the study exists to report.
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def system_name(records, path):
    """Name a run by the model that produced it, falling back to the filename."""
    models = {r.get("generator_model") for r in records if r.get("generator_model")}
    models.discard("")
    if len(models) == 1:
        return models.pop()
    return Path(path).stem


def dimension_stats(records, dimension, track=None):
    subset = [r for r in records if track is None or r.get("track") == track]
    scores = [s["score"] for r in subset for s in r.get("scores", [])
              if s["dimension"] == dimension and s["score"] is not None]
    unscored = sum(1 for r in subset for s in r.get("scores", [])
                   if s["dimension"] == dimension and s["score"] is None)
    if not scores:
        return None, unscored
    return statistics.mean(scores), unscored


def refusal_stats(records):
    refused = [r for r in records if "system_refused" in (r.get("flags") or [])]
    correct = [r for r in refused if "refusal_correct" in (r.get("flags") or [])]
    wrong = [r for r in refused if "refusal_on_in_scope_item" in (r.get("flags") or [])]
    return len(refused), len(correct), len(wrong)


def build_report(runs, dimensions):
    lines = ["# Benchmark results", ""]

    total = sum(len(r["records"]) for r in runs)
    lines += [f"Systems compared: **{len(runs)}** · answers judged: **{total}**", ""]

    # A stub judge emits fixed scores to exercise the plumbing. The resulting
    # table looks exactly like a real one, so the warning belongs in the artifact
    # rather than only in whatever message accompanied it -- a file on disk
    # outlives the conversation that produced it.
    judges = {j for r in runs for j in
              (x.get("judge_model", "") for x in r["records"]) if j}
    stubs = {j for j in judges if "stub" in j.lower() or j in ("", "unknown")}
    if stubs:
        lines += ["> 🚫 **NOT A MEASUREMENT.** These scores come from a stub judge "
                  f"({', '.join(sorted(stubs))}), which returns fixed values to "
                  "verify the pipeline runs. The numbers below are placeholders. "
                  "Re-run `judge.py` with a real model — and one that is not the "
                  "generator — before citing anything here.", ""]

    # Which dimensions actually carry data, stated before any numbers.
    unscorable = []
    for dimension, label in dimensions:
        if all(dimension_stats(r["records"], dimension)[0] is None for r in runs):
            unscorable.append(label)
    if unscorable:
        lines += ["> ⚠️ **Not scored: " + ", ".join(unscorable) + ".** "
                  "These dimensions are defined against a hand-authored gold "
                  "answer; none exist yet, so they are reported as missing rather "
                  "than omitted or averaged away.", ""]

    for track in ("text", "diagram"):
        present = [r for r in runs
                   if any(x.get("track") == track for x in r["records"])]
        if not present:
            continue

        lines += [f"## {track.capitalize()} track", "",
                  "| System | n | " + " | ".join(l for _, l in dimensions) + " |",
                  "|---|---:|" + "---:|" * len(dimensions)]

        for run in present:
            subset = [x for x in run["records"] if x.get("track") == track]
            cells = []
            for dimension, _ in dimensions:
                mean, unscored = dimension_stats(run["records"], dimension, track)
                cells.append(f"{mean:.2f}" if mean is not None else "—")
            lines.append(f"| {run['name']} | {len(subset)} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Guardrail", "",
              "| System | refusals | correct | on in-scope item |",
              "|---|---:|---:|---:|"]
    for run in runs:
        total_ref, correct, wrong = refusal_stats(run["records"])
        lines.append(f"| {run['name']} | {total_ref} | {correct} | {wrong} |")
    lines.append("")

    lines += ["## Notes", "",
              "- Dashes mark dimensions with no scored items, not zeros.",
              "- Tracks are reported separately by design: the proposal predicts "
              "the diagram track will underperform, and a combined mean would hide it.",
              "- A refusal is graded against whether the question was in scope, "
              "so a correct refusal is not counted as a bad answer.",
              ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Benchmark results table (point 25).")
    parser.add_argument("--judged", nargs="+", required=True,
                        help="one or more judged JSONL files (one per system)")
    parser.add_argument("--out", default=str(RESULTS_DIR / "benchmark.md"))
    args = parser.parse_args()

    from judge import RUBRICS
    dimensions = [(r.key, r.label) for r in RUBRICS]

    runs = []
    for path in args.judged:
        if not Path(path).exists():
            raise SystemExit(f"No such file: {path}")
        records = load_jsonl(path)
        if not records:
            raise SystemExit(f"{path} is empty.")
        runs.append({"name": system_name(records, path), "records": records})

    report = build_report(runs, dimensions)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")

    print(report)
    print(f"\nwrote -> {out}")


if __name__ == "__main__":
    main()
