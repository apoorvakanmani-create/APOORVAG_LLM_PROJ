"""
Phase 1, Point 6: Chunk sensibly.

Groups the paragraph records from extract_text.py by (chapter, section) so one
chunk roughly equals one concept, rather than splitting on a fixed character
count. A section that runs long is greedily packed into multiple chunks along
paragraph boundaries instead of one oversized chunk.
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEXT_DIR = PROJECT_ROOT / "data" / "extracted_text"

MAX_CHUNK_CHARS = 1200


def load_paragraphs(subject):
    path = TEXT_DIR / f"{subject}.jsonl"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def group_by_section(paragraphs):
    """Consecutive paragraphs sharing (chapter_number, section) form one group,
    preserving document order."""
    groups = []
    for para in paragraphs:
        key = (para["chapter_number"], para["section"])
        if groups and groups[-1]["key"] == key:
            groups[-1]["paragraphs"].append(para)
        else:
            groups.append({"key": key, "paragraphs": [para]})
    return groups


def pack_group_into_chunks(group):
    """Greedily pack a section's paragraphs into chunks under MAX_CHUNK_CHARS,
    never splitting a paragraph."""
    chunks = []
    current_paras = []
    current_len = 0

    for para in group["paragraphs"]:
        para_len = len(para["text"])
        if current_paras and current_len + para_len > MAX_CHUNK_CHARS:
            chunks.append(current_paras)
            current_paras = []
            current_len = 0
        current_paras.append(para)
        current_len += para_len

    if current_paras:
        chunks.append(current_paras)
    return chunks


def build_chunk_record(subject, paras, chunk_id):
    first = paras[0]
    pages = [p["page_number"] for p in paras]
    return {
        "subject": subject,
        "chapter_number": first["chapter_number"],
        "chapter_title": first["chapter_title"],
        "section": first["section"],
        "chunk_id": chunk_id,
        "page_start": min(pages),
        "page_end": max(pages),
        "text": " ".join(p["text"] for p in paras),
    }


def chunk_subject(subject):
    paragraphs = load_paragraphs(subject)
    if not paragraphs:
        print(f"[skip] {subject}: no extracted text found (run extract_text.py first)")
        return []

    groups = group_by_section(paragraphs)
    chunks = []
    for group in groups:
        for paras in pack_group_into_chunks(group):
            chunks.append(build_chunk_record(subject, paras, len(chunks)))
    return chunks


def main():
    manifest_subjects = [p.stem for p in TEXT_DIR.glob("*.jsonl") if not p.stem.endswith("_chunks")]

    for subject in manifest_subjects:
        chunks = chunk_subject(subject)
        if not chunks:
            continue

        out_path = TEXT_DIR / f"{subject}_chunks.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        print(f"[{subject}] wrote {len(chunks)} chunks -> {out_path}")


if __name__ == "__main__":
    main()
