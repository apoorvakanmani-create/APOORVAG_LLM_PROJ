"""
Phase 1, Point 5: Extract text with structure.

For each chapter in configs/chapter_manifest.json, walks the chapter's page
range in the source PDF and emits one JSONL record per paragraph, tagged with
subject, chapter_number, chapter_title, section, and page_number.

Section headings are detected via font-size/bold heuristics relative to the
document's median body font size, since NCERT PDFs don't expose a
machine-readable heading structure. Running headers/footers (page furniture
like "<Series> | Textbook of <Subject> | Grade 6" and "Reprint <year>") are
stripped by detecting lines that recur near-verbatim across most pages of a
chapter, before paragraphs are merged.
"""

import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "configs" / "chapter_manifest.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "extracted_text"

BOLD_FLAG = 1 << 4  # PyMuPDF span flags: bit 4 = bold
CHAPTER_OPENER_LABELS = {"chapter"}  # decorative label next to the big chapter-number graphic


def load_manifest():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def median_body_font_size(doc, sample_pages=20):
    sizes = [
        round(span["size"], 1)
        for page in doc[:sample_pages]
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span["text"].strip()
    ]
    return statistics.median(sizes) if sizes else 11.0


def is_noise_glyph(text):
    """Decorative artifacts like a lone page-number digit or a callout '?' icon."""
    return len(text) <= 3 and not re.search(r"[A-Za-z]", text)


# "Activity 4.1", "Table 4.1", "Fig. 3.2" -- always headings whatever they end with.
HEADING_PREFIX = re.compile(r"^(activity|table|fig(ure)?|box|section)\s*\d", re.I)


# A heading does not end on a dangling function word. Table column headers and
# callout text wrap mid-phrase ("Name of the", "Material which the", "More to"),
# which font size alone cannot tell apart from a real heading.
DANGLING_WORDS = {
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "by",
    "which", "that", "from", "at", "as", "is", "are", "was", "were", "do", "does",
}


def looks_like_heading_text(text):
    """Font size alone over-detects: NCERT bolds mid-sentence emphasis, table
    column headers and callout fragments at body size, which produced section
    labels like 'equally?', 'Name of the' and whole sentences. Real headings
    start capitalised, are not sentences, and do not end mid-phrase."""
    if HEADING_PREFIX.match(text):
        return True
    if not (text[:1].isupper() or text[:1].isdigit()):
        return False
    if text.endswith("."):
        return False
    # Keep genuine question headings ("What is Science?") but drop stray
    # fragments left behind by callout boxes ("equally?", "know!").
    if text.endswith(("?", "!")) and len(text.split()) < 3:
        return False
    words = text.rstrip("?!:").split()
    if words and words[-1].lower() in DANGLING_WORDS:
        return False
    return True


def is_heading(line_text, span, body_size):
    """`line_text` is the full line; `span` supplies the font attributes. These
    must be judged on the same string -- testing only the first span while
    storing the whole line let sentences through when their closing period
    happened to live in a later span."""
    text = line_text.strip()
    if not text or is_noise_glyph(text):
        return False
    if not looks_like_heading_text(text):
        return False
    is_bold = bool(span["flags"] & BOLD_FLAG)
    if span["size"] >= body_size + 1.5:
        return True
    if is_bold and span["size"] >= body_size - 0.5 and len(text.split()) <= 12:
        return True
    return False


def normalize_for_boilerplate(text):
    """Strip a trailing page number so the same running header/footer, printed
    with a different page number on each page, hashes to one repeated string."""
    return re.sub(r"\d+\s*$", "", text).strip()


def strip_running_boilerplate(records):
    """Drop lines that recur near-verbatim across a large fraction of the
    chapter's pages -- running headers/footers, not chapter content."""
    if not records:
        return records
    n_pages = len({r["page_number"] for r in records})
    threshold = max(2, math.ceil(n_pages * 0.3))
    counts = Counter(normalize_for_boilerplate(r["text"]) for r in records)
    boilerplate = {text for text, count in counts.items() if text and count >= threshold}
    return [r for r in records if normalize_for_boilerplate(r["text"]) not in boilerplate]


def extract_page_records(doc, page_number, subject, chapter_number, chapter_title, body_size, current_section):
    page = doc[page_number - 1]
    records = []

    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            line_text = "".join(span["text"] for span in spans).strip()
            if not line_text or line_text.lower() in CHAPTER_OPENER_LABELS:
                continue

            if is_heading(line_text, spans[0], body_size):
                current_section = line_text
                continue

            if is_noise_glyph(line_text):
                continue

            records.append({
                "subject": subject,
                "chapter_number": chapter_number,
                "chapter_title": chapter_title,
                "section": current_section,
                "page_number": page_number,
                "text": line_text,
            })

    return records, current_section


def merge_consecutive_lines(records):
    """PyMuPDF yields text line-by-line; collapse consecutive lines that share
    the same section/page/chapter back into paragraphs."""
    merged = []
    for rec in records:
        prev = merged[-1] if merged else None
        if prev and (prev["section"], prev["page_number"], prev["chapter_number"]) == (
            rec["section"], rec["page_number"], rec["chapter_number"]
        ):
            prev["text"] += " " + rec["text"]
        else:
            merged.append(dict(rec))
    return merged


def resolve_chapter_pdf(config, chapter):
    """NCERT ships one PDF per chapter, so a chapter's own pdf_path wins; a
    subject-level path remains supported for a single combined book."""
    path = chapter.get("pdf_path") or config.get("pdf_path")
    return PROJECT_ROOT / path if path else None


def chapter_page_range(chapter, doc):
    """Explicit bounds if given, else the whole file -- the normal case for a
    per-chapter PDF."""
    start = chapter.get("page_start", 1)
    end = chapter.get("page_end", len(doc))
    return start, min(end, len(doc))


def extract_subject(subject, config):
    all_records = []

    for chapter in config.get("chapters", []):
        pdf_path = resolve_chapter_pdf(config, chapter)
        if pdf_path is None or not pdf_path.exists():
            print(f"[skip] {subject} chapter {chapter['chapter_number']}: "
                  f"PDF not found at {pdf_path}")
            continue

        doc = fitz.open(pdf_path)
        body_size = median_body_font_size(doc)
        start, end = chapter_page_range(chapter, doc)

        chapter_records = []
        current_section = chapter["chapter_title"]
        for page_number in range(start, end + 1):
            page_records, current_section = extract_page_records(
                doc, page_number, subject,
                chapter["chapter_number"], chapter["chapter_title"],
                body_size, current_section,
            )
            chapter_records.extend(page_records)
        doc.close()

        # Strip boilerplate per chapter, not per subject: each chapter PDF is its
        # own document with its own repeating header/footer, and a whole-subject
        # frequency threshold would dilute a header that only recurs within one
        # chapter.
        chapter_records = strip_running_boilerplate(chapter_records)
        print(f"[{subject}] ch{chapter['chapter_number']} "
              f"'{chapter['chapter_title'][:40]}': pages {start}-{end}, "
              f"{len(chapter_records)} lines (body font {body_size})")
        all_records.extend(chapter_records)

    return merge_consecutive_lines(all_records)


def main():
    manifest = load_manifest()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for subject, config in manifest.items():
        if subject.startswith("_"):
            continue

        records = extract_subject(subject, config)
        if not records:
            continue

        out_path = OUTPUT_DIR / f"{subject}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f"[{subject}] wrote {len(records)} records -> {out_path}")


if __name__ == "__main__":
    main()
