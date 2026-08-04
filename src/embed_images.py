"""
Phase 2, Point 10: Embed image chunks.

Takes the "embed the description" path the plan recommends over a CLIP/ColPali
image embedder: each figure is indexed by its *text* description, which suits
exam-style questions better and keeps the T4 VRAM budget free for the
generator and VLM.

Per-image text is chosen best-available:
  1. `description` -- the vision-model caption from Phase 1, point 8
  2. `caption`     -- the proximity-matched PDF caption from point 7

A bare caption like "A Coast" is a thin retrieval target, so the embedded
string is prefixed with chapter context. Figures with neither description nor
caption cannot be indexed on this path and are reported, not silently dropped;
running point 8 is what closes that gap.

Records land in the same Chroma collection as the text chunks, tagged
`type: "image"` and carrying `image_path` so Phase 3 can route an image hit to
the vision model.
"""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = PROJECT_ROOT / "data" / "extracted_images"
VECTOR_DB_DIR = PROJECT_ROOT / "data" / "vector_db"
COLLECTION_NAME = "ncert_tutor"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_image_records(subject):
    path = IMAGE_DIR / f"{subject}_images.jsonl"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def describing_text(record):
    """Best available text for this figure, and which source it came from."""
    description = (record.get("description") or "").strip()
    if description:
        return description, "description"
    caption = (record.get("caption") or "").strip()
    if caption:
        return caption, "caption"
    return None, None


def build_embedding_text(record, text):
    """Give a short caption enough context to retrieve well on its own."""
    return (
        f"Figure from {record['chapter_title']} "
        f"(Chapter {record['chapter_number']}, page {record['page_number']}): {text}"
    )


def image_record_id(subject, record, index):
    return f"{subject}-ch{record['chapter_number']}-image-{index}"


def embed_subject(subject, model, collection):
    records = load_image_records(subject)
    if not records:
        print(f"[skip] {subject}: no image manifest found (run extract_images.py first)")
        return 0, 0

    indexable, skipped, sources = [], 0, {"description": 0, "caption": 0}
    for index, record in enumerate(records):
        text, source = describing_text(record)
        if not text:
            skipped += 1
            continue
        sources[source] += 1
        indexable.append((index, record, text, source))

    if not indexable:
        print(f"[{subject}] no figures have a description or caption yet -- "
              f"run Phase 1 point 8 to generate descriptions")
        return 0, skipped

    documents = [build_embedding_text(rec, text) for _, rec, text, _ in indexable]
    embeddings = model.encode(documents, show_progress_bar=False, normalize_embeddings=True).tolist()

    collection.upsert(
        ids=[image_record_id(subject, rec, index) for index, rec, _, _ in indexable],
        embeddings=embeddings,
        documents=documents,
        metadatas=[{
            "type": "image",
            "subject": rec["subject"],
            "chapter_number": rec["chapter_number"],
            "chapter_title": rec["chapter_title"],
            "page_start": rec["page_number"],
            "page_end": rec["page_number"],
            "image_path": rec["image_path"],
            "text_source": source,
            # Set by point 8 for page furniture (banners, QR codes, borders).
            # Kept in the index but filterable, so decorative assets don't
            # compete with real diagrams in diagram-track retrieval.
            "is_decorative": bool(rec.get("is_decorative", False)),
        } for _, rec, _, source in indexable],
    )

    print(f"[{subject}] embedded {len(indexable)} figures "
          f"({sources['description']} from vision descriptions, "
          f"{sources['caption']} from PDF captions)")
    return len(indexable), skipped


def main():
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    collection = client.get_or_create_collection(COLLECTION_NAME)

    model = SentenceTransformer(EMBEDDING_MODEL)

    subjects = [p.name.removesuffix("_images.jsonl") for p in IMAGE_DIR.glob("*_images.jsonl")]
    total_skipped = 0
    for subject in subjects:
        _, skipped = embed_subject(subject, model, collection)
        total_skipped += skipped

    if total_skipped:
        print(f"[info] {total_skipped} figure(s) have no caption and are excluded by design "
              f"-- the index covers captioned figures only. Running Phase 1 point 8 "
              f"(vision captioning) would generate descriptions and bring them in.")

    print(f"Collection '{COLLECTION_NAME}' now has {collection.count()} total records.")


if __name__ == "__main__":
    main()
