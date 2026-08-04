"""
Phase 2, Point 11: Store everything in one vector DB.

Text chunks (point 9) and image chunks (point 10) share a single Chroma
collection distinguished by a `type` metadata field, rather than living in
separate per-modality stores -- so Phase 3 retrieval can pull mixed text+image
evidence in one query, or filter down to a chapter/modality, without querying
two indexes and merging scores that aren't comparable.

This script builds the whole store end to end and verifies it is filterable.

    python src/build_vector_store.py            # build (upsert, idempotent)
    python src/build_vector_store.py --reset    # drop and rebuild from scratch
"""

import argparse
from collections import Counter
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

import embed_images
import embed_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTOR_DB_DIR = PROJECT_ROOT / "data" / "vector_db"
COLLECTION_NAME = "ncert_tutor"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TEXT_DIR = PROJECT_ROOT / "data" / "extracted_text"
IMAGE_DIR = PROJECT_ROOT / "data" / "extracted_images"


def get_collection(client, reset=False):
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"[reset] dropped existing collection '{COLLECTION_NAME}'")
        except Exception:
            pass  # nothing to drop on a first run
    return client.get_or_create_collection(COLLECTION_NAME)


def report_contents(collection):
    """Break the collection down by type and chapter -- proves both modalities
    landed in one place with usable metadata."""
    everything = collection.get(include=["metadatas"])
    metadatas = everything["metadatas"]
    if not metadatas:
        print("Collection is empty.")
        return

    by_type = Counter(m["type"] for m in metadatas)
    by_chapter = Counter((m["subject"], m["chapter_number"]) for m in metadatas)

    print(f"\nCollection '{COLLECTION_NAME}': {len(metadatas)} records")
    for record_type, count in sorted(by_type.items()):
        print(f"  type={record_type:<6} {count}")
    for (subject, chapter), count in sorted(by_chapter.items()):
        print(f"  {subject} chapter {chapter}: {count}")


def verify_filtering(collection, model):
    """Confirm the single collection supports the filtered retrieval Phase 3
    depends on: mixed, text-only, image-only, and chapter-scoped."""
    query = "What does a coastal region look like?"
    embedding = model.encode([query], normalize_embeddings=True).tolist()

    checks = [
        ("unfiltered (mixed text+image)", None),
        ("text only", {"type": "text"}),
        ("images only", {"type": "image"}),
        ("chapter 1 only", {"chapter_number": 1}),
    ]

    print(f"\nFilter verification -- query: {query!r}")
    for label, where in checks:
        result = collection.query(
            query_embeddings=embedding,
            n_results=3,
            **({"where": where} if where else {}),
        )
        metadatas = result["metadatas"][0]
        if not metadatas:
            print(f"  {label:<30} -> no hits")
            continue
        top = metadatas[0]
        types = ",".join(sorted({m["type"] for m in metadatas}))
        detail = top.get("image_path") or top.get("section", "")
        print(f"  {label:<30} -> {len(metadatas)} hits [types: {types}] top: {detail}")


def main():
    parser = argparse.ArgumentParser(description="Build the unified NCERT vector store.")
    parser.add_argument("--reset", action="store_true",
                        help="drop the collection and rebuild from scratch")
    args = parser.parse_args()

    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    collection = get_collection(client, reset=args.reset)

    model = SentenceTransformer(EMBEDDING_MODEL)

    print("== Point 9: embedding text chunks ==")
    for path in sorted(TEXT_DIR.glob("*_chunks.jsonl")):
        subject = path.name.removesuffix("_chunks.jsonl")
        count = embed_text.embed_subject(subject, model, collection)
        if count:
            print(f"[{subject}] embedded {count} text chunks")

    print("\n== Point 10: embedding image chunks ==")
    total_skipped = 0
    for path in sorted(IMAGE_DIR.glob("*_images.jsonl")):
        subject = path.name.removesuffix("_images.jsonl")
        _, skipped = embed_images.embed_subject(subject, model, collection)
        total_skipped += skipped
    if total_skipped:
        print(f"[info] {total_skipped} uncaptioned figure(s) excluded by design "
              f"(captioned-figures-only index)")

    report_contents(collection)
    verify_filtering(collection, model)


if __name__ == "__main__":
    main()
