"""
Phase 2, Point 9: Embed text chunks.

Loads the chunks written by chunk_text.py, embeds each chunk's text with a
sentence-transformers model, and upserts them into the persistent Chroma
collection at data/vector_db/ -- the same collection Phase 2, points 10-11
extend with image embeddings, tagged `type: "text"` so everything ends up in
one filterable collection instead of separate per-step artifacts.
"""

import json
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEXT_DIR = PROJECT_ROOT / "data" / "extracted_text"
VECTOR_DB_DIR = PROJECT_ROOT / "data" / "vector_db"
COLLECTION_NAME = "ncert_tutor"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# Exercise sections ("Let us enhance our learning") are the textbook's own
# assessment material, and Phase 6 harvests the evaluation questions from them.
# Indexing them creates train/test contamination: an eval question retrieves
# *itself* at distance ~1e-13, so the model is handed the question list as
# "evidence" and continues the pattern instead of answering. Observed directly --
# two of five answers came back as lists of further questions.
#
# They are excluded from the index. The cost is small (18 of 433 chunks) and the
# summary content they carry is repeated in the chapter body anyway. Pass
# include_exercises=True to measure the contaminated behaviour deliberately.
EXERCISE_SECTION = re.compile(r"let us enhance our learning|exercise", re.I)


def load_chunks(subject, include_exercises=False):
    path = TEXT_DIR / f"{subject}_chunks.jsonl"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    if include_exercises:
        return chunks

    kept = [c for c in chunks
            if not EXERCISE_SECTION.search(c.get("section") or "")]
    dropped = len(chunks) - len(kept)
    if dropped:
        print(f"[{subject}] excluded {dropped} exercise-section chunk(s) from the "
              f"index (eval questions are harvested from them)")
    return kept


def chunk_record_id(subject, chunk):
    return f"{subject}-ch{chunk['chapter_number']}-text-{chunk['chunk_id']}"


def embed_subject(subject, model, collection):
    chunks = load_chunks(subject)
    if not chunks:
        print(f"[skip] {subject}: no chunks found (run chunk_text.py first)")
        return 0

    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True).tolist()

    collection.upsert(
        ids=[chunk_record_id(subject, c) for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[{
            "type": "text",
            # Always False for prose, but the field must exist on every record:
            # Chroma matches only documents that have the key, so a query
            # filtering `is_decorative=False` would silently return zero text
            # chunks if only images carried it.
            "is_decorative": False,
            "subject": c["subject"],
            "chapter_number": c["chapter_number"],
            "chapter_title": c["chapter_title"],
            "section": c["section"],
            "page_start": c["page_start"],
            "page_end": c["page_end"],
        } for c in chunks],
    )
    return len(chunks)


def main():
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
    collection = client.get_or_create_collection(COLLECTION_NAME)

    model = SentenceTransformer(EMBEDDING_MODEL)

    subjects = [p.name.removesuffix("_chunks.jsonl") for p in TEXT_DIR.glob("*_chunks.jsonl")]
    for subject in subjects:
        count = embed_subject(subject, model, collection)
        if count:
            print(f"[{subject}] embedded {count} text chunks -> collection '{COLLECTION_NAME}'")

    print(f"Collection '{COLLECTION_NAME}' now has {collection.count()} total records.")


if __name__ == "__main__":
    main()
