"""
Phase 6, Point 25 (the runner): produce answers for the judge to grade.

Feeds evaluation questions through `Answerer` and writes the JSONL that
`judge.py --answers` consumes. Run it once per system to get the
primary-vs-baseline comparison the plan asks for:

    python src/run_benchmark.py --backend qwen2-vl    --out results/answers_qwen.jsonl
    python src/run_benchmark.py --backend gpt-4o-mini --out results/answers_gpt.jsonl
    python src/run_benchmark.py --backend stub --limit 5      # smoke test, no model

    python src/run_benchmark.py --source probes --out results/answers_probes.jsonl

Design decisions worth knowing:

* **Unusable questions are excluded by default.** Point 21's harvest contains
  items whose question text did not survive PDF extraction -- fill-in-the-blank
  stubs with the gap missing, option rows from matching exercises, and diagram
  placeholders still reading "[TO AUTHOR]". Sending those to a model produces
  answers that measure extraction damage, not tutoring quality. `--include-flagged`
  overrides; the skip count is always reported so the exclusion is visible.

* **The guardrail stays ON.** It is part of the system under test, so switching it
  off would benchmark something the student never uses. A refusal is recorded as a
  refusal; `judge.py` grades it against `expected_in_scope` rather than as a bad
  answer.

* **Resumable.** Answering ~100 questions on a local 2B model takes hours. Items
  already present in the output file are skipped, so an interrupted run continues
  instead of restarting.

* **Retrieved context is captured per item.** The judge needs it to score
  groundedness, and RAGAS-style faithfulness metrics would need it too. Capturing
  it at answer time is the only honest option -- reconstructing it later could
  retrieve different evidence if the index changed.
"""

import argparse
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_FILE = PROJECT_ROOT / "eval_set" / "eval_questions.jsonl"
PROBE_FILE = PROJECT_ROOT / "eval_set" / "scope_probes.json"
RESULTS_DIR = PROJECT_ROOT / "results"

PLACEHOLDER = "[TO AUTHOR]"


def load_eval_items(include_flagged=False):
    """Evaluation questions, with unusable ones filtered out by default."""
    if not EVAL_FILE.exists():
        raise SystemExit(f"No eval set at {EVAL_FILE} -- run build_eval_set.py first.")

    items, skipped = [], []
    with EVAL_FILE.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            question = record.get("question", "")

            # Explicitly dropped during authoring. Checked first because dropping
            # also clears `needs_gold_answer`, so a dropped item would otherwise
            # look authored and slip through every later filter.
            if record.get("dropped"):
                skipped.append((record["id"], "dropped during authoring"))
                continue

            # A placeholder is never runnable, regardless of --include-flagged:
            # there is no question to answer yet.
            if PLACEHOLDER in question:
                skipped.append((record["id"], "diagram placeholder not yet authored"))
                continue
            if record.get("needs_review") and not include_flagged:
                skipped.append((record["id"],
                                record.get("review_note") or "flagged for review"))
                continue

            items.append({
                "item_id": record["id"],
                "question": question,
                "track": record.get("track", "text"),
                "gold_answer": record.get("gold_answer"),
                "chapter_number": record.get("chapter_number"),
                "question_type": record.get("question_type"),
                # Diagram items name the figure they are about. Passing it stops
                # the diagram track from silently measuring retrieval instead:
                # left to similarity, the correct figure reached the model in
                # only 1 of 9 items, because "this photograph" identifies nothing.
                "figure_path": record.get("image_path"),
                # Harvested from the textbook itself, so every item is in scope.
                "expected_in_scope": True,
            })
    return items, skipped


def load_probe_items():
    """Scope probes, for measuring the guardrail as part of the benchmark.

    `expected_in_scope` comes from the label, so a correct refusal on an
    off-syllabus probe is recorded as correct rather than as a failed answer.
    """
    probes = json.loads(PROBE_FILE.read_text(encoding="utf-8"))
    items = []
    for label, questions in probes.items():
        if label.startswith("_"):
            continue
        in_scope = label != "off_syllabus"
        for n, question in enumerate(questions, 1):
            items.append({
                "item_id": f"probe-{label[:12]}-{n:03d}",
                "question": question,
                "track": "scope",
                "gold_answer": None,
                "chapter_number": None,
                "question_type": label,
                "expected_in_scope": in_scope,
            })
    return items, []


def already_done(out_path):
    """Item ids present in an existing output file, for resumption."""
    if not out_path.exists():
        return set()
    done = set()
    with out_path.open(encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["item_id"])
            except (ValueError, KeyError):
                continue
    return done


def answer_to_record(item, result, generator_model, elapsed):
    """Flatten an AnswerResult into the shape judge.py expects."""
    return {
        **item,
        "system_answer": result.answer,
        "generator_model": generator_model,
        "route": result.route,
        "routed_by": result.routed_by,
        "refused": result.refused,
        "image_used": result.image_used,
        # What the judge scores groundedness against.
        "context": [chunk.text for chunk in result.evidence],
        "citations": result.citations,
        "best_distance": (result.scope.best_distance if result.scope else None),
        "seconds": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run evaluation questions through the answering pipeline.")
    parser.add_argument("--backend", default="qwen2-vl")
    parser.add_argument("--source", choices=("eval", "probes"), default="eval")
    parser.add_argument("--out", help="output JSONL (default results/answers_<backend>.jsonl)")
    parser.add_argument("--limit", type=int, help="answer only the first N pending items")
    parser.add_argument("--k", type=int, default=4, help="chunks retrieved per question")
    parser.add_argument("--include-flagged", action="store_true",
                        help="also run items flagged for review (default: skip)")
    parser.add_argument("--no-guardrail", action="store_true",
                        help="disable the syllabus guardrail (not recommended: it is "
                             "part of the system under test)")
    parser.add_argument("--restart", action="store_true",
                        help="ignore any existing output and start over")
    args = parser.parse_args()

    if args.source == "probes":
        items, skipped = load_probe_items()
    else:
        items, skipped = load_eval_items(args.include_flagged)

    if skipped:
        print(f"skipped {len(skipped)} unusable item(s):")
        for item_id, reason in skipped[:5]:
            print(f"  {item_id}: {reason}")
        if len(skipped) > 5:
            print(f"  ... and {len(skipped) - 5} more")
        print()

    if not items:
        raise SystemExit("Nothing runnable. Author some questions, or pass "
                         "--include-flagged to run the flagged ones anyway.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else RESULTS_DIR / f"answers_{args.backend}.jsonl"
    if args.restart and out_path.exists():
        out_path.unlink()

    done = already_done(out_path)
    pending = [i for i in items if i["item_id"] not in done]
    if done:
        print(f"resuming: {len(done)} already answered, {len(pending)} pending")
    if args.limit:
        pending = pending[:args.limit]

    if not pending:
        print("all items already answered -- nothing to do.")
        return

    # Imported here so --help works without loading a model.
    from answer import BACKENDS, Answerer
    from guardrail import DEFAULT_THRESHOLD

    backend = BACKENDS[args.backend]()
    generator_model = getattr(backend, "model_id", args.backend)
    answerer = Answerer(backend=backend)
    threshold = None if args.no_guardrail else DEFAULT_THRESHOLD

    print(f"answering {len(pending)} item(s) with {generator_model} "
          f"(guardrail {'off' if threshold is None else f'on @ {threshold}'})\n")

    counts = {"answered": 0, "refused": 0, "failed": 0}
    started = time.time()

    # Append per item: a crash keeps everything already answered.
    with out_path.open("a", encoding="utf-8") as f:
        for n, item in enumerate(pending, 1):
            t0 = time.time()
            try:
                result = answerer.answer(item["question"], k=args.k,
                                         threshold=threshold,
                                         figure_path=item.get("figure_path"))
            except Exception as exc:
                counts["failed"] += 1
                print(f"  [{n}/{len(pending)}] {item['item_id']} FAILED: {exc}")
                continue

            record = answer_to_record(item, result, generator_model, time.time() - t0)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

            if result.refused:
                counts["refused"] += 1
                tag = "REFUSED"
                # A refusal on an item we expect to be answerable is a real miss.
                if item["expected_in_scope"]:
                    tag = "REFUSED (in-scope!)"
            else:
                counts["answered"] += 1
                tag = f"{result.route}/{result.routed_by}"

            print(f"  [{n}/{len(pending)}] {item['item_id']:18} {tag:22} "
                  f"{record['seconds']:5.1f}s  {result.answer[:44].replace(chr(10), ' ')}")

    elapsed = time.time() - started
    print(f"\nanswered={counts['answered']} refused={counts['refused']} "
          f"failed={counts['failed']}  in {elapsed / 60:.1f} min")
    print(f"-> {out_path}")

    missing_gold = sum(1 for i in pending if not i.get("gold_answer"))
    if missing_gold:
        print(f"\nNote: {missing_gold} of {len(pending)} item(s) have no gold answer, so "
              f"factual correctness and completeness will come back unscored.")
    print(f"Next: python src/judge.py --answers {out_path} --judge gpt-4o")


if __name__ == "__main__":
    main()
