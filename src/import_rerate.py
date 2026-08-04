"""
Phase 6, Point 24 (re-rating): merge a focused re-rating into the human ratings.

Round 1 scored 17 of 20 items exactly 4 on factual correctness, including answers
that contradict their reference ("myopia" for night blindness, a rhododendron
called a wind turbine). With that little spread the correlation is undefined, and
the numbers would report the tutor as far more accurate than measurement shows.

This merges only `factual_correctness` from eval_set/rerate_sheet.md, leaving the
other three dimensions from round 1 untouched -- they were not disputed, and
re-rating everything would discard usable work.

    python src/import_rerate.py
"""

import json
import re
import statistics
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SHEET = PROJECT_ROOT / "eval_set" / "rerate_sheet.md"
HUMAN = PROJECT_ROOT / "eval_set" / "human_ratings.jsonl"

MARKER = re.compile(r"^<!--\s*rate:\s*(\S+)\s*-->\s*$")
FIELD = re.compile(r"^([A-Z_]+):\s*(.*)$")


def main():
    if not SHEET.exists():
        raise SystemExit(f"No re-rating sheet at {SHEET}")

    updates, current = {}, None
    for line in SHEET.read_text(encoding="utf-8").splitlines():
        m = MARKER.match(line.strip())
        if m:
            current = m.group(1)
            updates[current] = {}
            continue
        if current is None:
            continue
        f = FIELD.match(line.strip())
        if not f:
            continue
        key, value = f.group(1), f.group(2).strip()
        if key == "FACTUAL_CORRECTNESS":
            d = re.search(r"[1-5]", value)
            if d:
                updates[current]["score"] = int(d.group())
        elif key == "NOTES":
            updates[current]["notes"] = value

    ratings = [json.loads(l) for l in HUMAN.open(encoding="utf-8")]
    by_id = {r["item_id"]: r for r in ratings}

    changed = blank = 0
    for item_id, upd in updates.items():
        if "score" not in upd:
            blank += 1
            continue
        rec = by_id.get(item_id)
        if rec is None:
            continue
        old = rec["scores"].get("factual_correctness")
        rec["scores"]["factual_correctness"] = upd["score"]
        rec["rerated"] = True
        rec["round1_factual_correctness"] = old
        if upd.get("notes"):
            rec["rerate_notes"] = upd["notes"]
        changed += 1
        print(f"  {item_id}: {old} -> {upd['score']}")

    with HUMAN.open("w", encoding="utf-8") as f:
        for r in ratings:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nupdated {changed} item(s)" + (f", {blank} left blank" if blank else ""))
    vals = [r["scores"]["factual_correctness"] for r in ratings
            if "factual_correctness" in r["scores"]]
    print(f"factual_correctness now: mean {statistics.mean(vals):.2f}  "
          f"stdev {statistics.pstdev(vals):.2f}  (round 1: mean 3.80 stdev 0.51)")
    if statistics.pstdev(vals) < 0.7:
        print("\nWARNING: spread is still low. A correlation needs the ratings to")
        print("discriminate between good and bad answers, or it cannot be computed.")


if __name__ == "__main__":
    main()
