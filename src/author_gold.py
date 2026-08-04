"""
Phase 6, Point 21 (authoring aid): write gold answers faster, by hand.

Exports the evaluation questions to an editable Markdown worksheet with the
relevant textbook passages beside each one, so answers are written from the real
source instead of hunting for it. Import reads the filled worksheet back into
eval_questions.jsonl.

    python src/author_gold.py --export --chapter 3
    #  ... edit eval_set/authoring_worksheet.md ...
    python src/author_gold.py --import
    python src/author_gold.py --status

WHAT THIS TOOL DOES NOT DO
--------------------------
It never drafts an answer. Every passage it shows is **quoted verbatim from the
textbook index** -- this is retrieval and formatting, not generation. A gold
answer drafted by a model and rubber-stamped by a human carries the same
circularity problem as one generated outright: the benchmark would be scoring
model output against model output, and point 24's judge-vs-human correlation
would be measuring nothing. The ANSWER field is left blank on purpose.

Two passage sets are shown per question, because they serve different needs:

* **Source context** -- the chunk the question was harvested from. Harvested
  exercise questions are often not self-contained ("Which deficiency disease is
  *she* suffering from?"), and this is where "she" is introduced. It is also why
  the worksheet lets you edit the QUESTION, not only the answer.
* **Likely answer passages** -- retrieved from the same chapter, which is where
  the answer itself usually lives. Chapter-filtered because a whole-corpus search
  on a narrative question retrieves poorly (the same weakness that produced the
  guardrail's false refusals).
"""

import argparse
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_FILE = PROJECT_ROOT / "eval_set" / "eval_questions.jsonl"
WORKSHEET = PROJECT_ROOT / "eval_set" / "authoring_worksheet.md"

ITEM_MARKER = re.compile(r"^<!--\s*item:\s*(\S+)\s*-->\s*$")
FIELD = re.compile(r"^(QUESTION|ANSWER|STATUS):\s*(.*)$")
VALID_STATUS = ("pending", "done", "drop")

PLACEHOLDER = "[TO AUTHOR]"
MIN_ANSWER_CHARS = 3


def validate_entry(item, question, answer):
    """Problems that make an item unusable as a benchmark question.

    Checked at import rather than at run time. Every one of these was found by
    inspecting a real filled worksheet *after* import, which is too late: a
    placeholder question sent to the tutor is unanswerable, and the judge then
    scores the resulting failure as the tutor's fault rather than the eval set's.

    Returns a list of problems; an empty list means the entry is accepted.
    """
    problems = []

    if PLACEHOLDER in question:
        problems.append(
            "QUESTION is still the placeholder — write the actual question above "
            "your answer (the figure caption is only a hint, not a question)")

    if len(answer) < MIN_ANSWER_CHARS:
        problems.append(f"ANSWER is only {answer!r} — too short to grade against")

    # An answer that merely restates the question grades as trivially complete.
    if answer and answer.strip().lower() == question.strip().lower():
        problems.append("ANSWER is identical to the QUESTION")

    if item.get("track") == "diagram" and question.lower().startswith("write a question"):
        problems.append("QUESTION still reads as an instruction, not a question")

    return problems


def load_items():
    if not EVAL_FILE.exists():
        raise SystemExit(f"No eval set at {EVAL_FILE} -- run build_eval_set.py first.")
    with EVAL_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_items(items):
    """Atomic write -- a half-written eval set would lose authored answers."""
    tmp = EVAL_FILE.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp.replace(EVAL_FILE)


def source_chunk_for(item, chunks):
    """The chunk this question was harvested from -- supplies the narrative
    context a standalone exercise question is missing."""
    for chunk in chunks:
        if (chunk.get("chapter_number") == item.get("chapter_number")
                and chunk.get("section") == item.get("source_section")):
            return chunk
    return None


def export(args):
    items = load_items()
    chunks = [json.loads(l) for l in
              (PROJECT_ROOT / "data" / "extracted_text" / "science_chunks.jsonl")
              .open(encoding="utf-8")]

    selected = [i for i in items if i.get("needs_gold_answer")]
    if args.chapter:
        selected = [i for i in selected if i.get("chapter_number") == args.chapter]
    if args.only:
        selected = [i for i in selected if i.get("track") == args.only]
    if not args.include_flagged:
        selected = [i for i in selected
                    if not i.get("needs_review") or i.get("track") == "diagram"]
    if args.limit:
        selected = selected[:args.limit]

    if not selected:
        raise SystemExit("Nothing to author with those filters.")

    # Retriever is only needed for the reference passages.
    from retrieve import Retriever
    retriever = Retriever()

    lines = [
        "# Gold answer worksheet",
        "",
        "Fill in each `ANSWER:` from the textbook passages shown. Edit `QUESTION:`",
        "if it is not self-contained (harvested exercises often say \"she\" or",
        "\"the second visit\"). Set `STATUS: done` when finished, or `STATUS: drop`",
        "to exclude the item.",
        "",
        "Only the fenced block under each heading is read back on import --",
        "everything else is reference material and is ignored.",
        "",
        f"Items in this worksheet: **{len(selected)}**",
        "",
    ]

    by_chapter = {}
    for item in selected:
        by_chapter.setdefault(item.get("chapter_number") or 0, []).append(item)

    for chapter in sorted(by_chapter):
        first = by_chapter[chapter][0]
        lines += ["---", "", f"## Chapter {chapter} — {first.get('chapter_title','')}", ""]

        for item in by_chapter[chapter]:
            lines += [f"### `{item['id']}`  ({item.get('question_type')}, "
                      f"{item.get('track')} track)",
                      "",
                      f"*{item.get('source_citation','')}*",
                      ""]

            if item.get("image_path"):
                lines += [f"**Figure to open:** `{item['image_path']}`", ""]

            if item.get("needs_review"):
                lines += [f"> ⚠️ {item.get('review_note','flagged')}", ""]

            source = source_chunk_for(item, chunks)
            if source:
                lines += ["<details><summary>Source context (where this question "
                          "came from)</summary>", "",
                          "> " + source["text"][:900].replace("\n", " "), "",
                          "</details>", ""]

            # Chapter-scoped retrieval: the answer usually lives in the same chapter.
            query = re.sub(r"^\[TO AUTHOR\][^:]*:\s*", "", item["question"])
            try:
                hits = retriever.retrieve(query, k=3, chapter=item.get("chapter_number"))
            except Exception:
                hits = []
            if hits:
                lines += ["<details open><summary>Likely answer passages "
                          "(verbatim from the textbook)</summary>", ""]
                for hit in hits:
                    tag = "FIGURE" if hit.type == "image" else "TEXT"
                    lines += [f"- **[{tag}]** {hit.text[:420].replace(chr(10), ' ')}",
                              f"  <br>*{hit.citation}*"]
                lines += ["", "</details>", ""]

            lines += ["```",
                      f"<!-- item: {item['id']} -->",
                      f"QUESTION: {item['question']}",
                      "ANSWER:",
                      "STATUS: pending",
                      "```",
                      ""]

    WORKSHEET.parent.mkdir(parents=True, exist_ok=True)
    WORKSHEET.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {len(selected)} item(s) -> {WORKSHEET}")
    print("Edit it, then: python src/author_gold.py --import")


def parse_worksheet(text):
    """Read back the fenced blocks. Values may wrap across lines."""
    parsed, current, field = {}, None, None

    for line in text.splitlines():
        marker = ITEM_MARKER.match(line.strip())
        if marker:
            current = marker.group(1)
            parsed[current] = {"QUESTION": "", "ANSWER": "", "STATUS": "pending"}
            field = None
            continue
        if current is None:
            continue

        match = FIELD.match(line.strip())
        if match:
            field = match.group(1)
            parsed[current][field] = match.group(2).strip()
        elif field and line.strip() and not line.strip().startswith("```"):
            parsed[current][field] = (parsed[current][field] + " " + line.strip()).strip()
        elif line.strip().startswith("```"):
            field = None
    return parsed


def do_import(args):
    if not WORKSHEET.exists():
        raise SystemExit(f"No worksheet at {WORKSHEET} -- run --export first.")

    parsed = parse_worksheet(WORKSHEET.read_text(encoding="utf-8"))
    items = load_items()
    by_id = {i["id"]: i for i in items}

    updated = dropped = skipped = unknown = 0
    bad_status, rejected = [], []

    for item_id, fields in parsed.items():
        item = by_id.get(item_id)
        if item is None:
            unknown += 1
            continue

        status = (fields.get("STATUS") or "pending").strip().lower()
        if status not in VALID_STATUS:
            bad_status.append((item_id, status))
            continue

        if status == "drop":
            item["dropped"] = True
            item["needs_gold_answer"] = False
            dropped += 1
            continue

        answer = (fields.get("ANSWER") or "").strip()
        question = (fields.get("QUESTION") or "").strip()

        # An empty answer is not an error -- it means "not finished yet".
        if not answer:
            skipped += 1
            continue

        problems = validate_entry(item, question, answer)
        if problems and not args.force:
            rejected.append((item_id, problems))
            continue

        if question and question != item["question"]:
            item["question_original"] = item["question"]
            item["question"] = question
        item["gold_answer"] = answer
        item["needs_gold_answer"] = False
        # The question text was reviewed while authoring, so clear the flag.
        if item.get("needs_review") and PLACEHOLDER not in question:
            item["needs_review"] = False
        if problems:
            item["import_warnings"] = [p for p in problems]
        updated += 1

    save_items(items)
    print(f"imported: {updated} authored, {dropped} dropped, "
          f"{skipped} still blank, {unknown} unknown id(s)")
    for item_id, status in bad_status:
        print(f"  [warn] {item_id}: unrecognised STATUS {status!r} "
              f"(expected one of {VALID_STATUS}) -- left untouched")

    if rejected:
        print(f"\nREJECTED {len(rejected)} entr(ies) -- not imported, your text is "
              f"still in the worksheet:")
        for item_id, problems in rejected:
            print(f"  {item_id}:")
            for problem in problems:
                print(f"    - {problem}")
        print("\nFix them in the worksheet and re-import. Use --force to import "
              "anyway (they will be tagged `import_warnings`).")

    status_report(items)


def status_report(items=None):
    items = items or load_items()
    live = [i for i in items if not i.get("dropped")]
    authored = [i for i in live if not i.get("needs_gold_answer")]
    runnable = [i for i in live
                if "[TO AUTHOR]" not in i["question"] and not i.get("needs_review")]

    print(f"\neval set: {len(items)} item(s) ({len(items) - len(live)} dropped)")
    print(f"  gold answers authored : {len(authored)}/{len(live)}")
    print(f"  runnable questions    : {len(runnable)}")
    for track in ("text", "diagram"):
        subset = [i for i in live if i.get("track") == track]
        done = [i for i in subset if not i.get("needs_gold_answer")]
        print(f"  {track:8} track        : {len(done)}/{len(subset)} authored")
    if not authored:
        print("\n  Benchmark still blocked: factual correctness and completeness "
              "cannot be scored without gold answers.")


def main():
    parser = argparse.ArgumentParser(description="Author gold answers by hand (point 21).")
    parser.add_argument("--export", action="store_true", help="write the worksheet")
    parser.add_argument("--import", dest="do_import", action="store_true",
                        help="read the worksheet back into the eval set")
    parser.add_argument("--status", action="store_true", help="show authoring progress")
    parser.add_argument("--chapter", type=int, help="export only this chapter")
    parser.add_argument("--only", choices=("text", "diagram"), help="export one track")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-flagged", action="store_true",
                        help="also export text items flagged for review")
    parser.add_argument("--force", action="store_true",
                        help="import entries that fail validation, tagging "
                             "them with import_warnings")
    args = parser.parse_args()

    if args.export:
        export(args)
    elif args.do_import:
        do_import(args)
    elif args.status:
        status_report()
    else:
        parser.error("pass --export, --import or --status")


if __name__ == "__main__":
    main()
