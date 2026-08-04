"""
Phase 3, Point 12: Retrieve on a query.

Embeds a question with the same model used to build the index and pulls the
top-k most relevant chunks from the unified collection -- text and image
together, since Phase 2 point 11 deliberately kept both modalities in one
filterable collection so a single query returns mixed evidence.

Optional filters: chapter, subject, modality, and decorative page furniture
(banners/QR codes flagged by point 8), which is excluded by default so it does
not displace real diagrams.

    python src/retrieve.py "why do we need to eat food?"
    python src/retrieve.py "how does a magnet work?" --chapter 4 --k 3
    python src/retrieve.py "what does a coast look like?" --type image
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTOR_DB_DIR = PROJECT_ROOT / "data" / "vector_db"
COLLECTION_NAME = "ncert_tutor"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class RetrievedChunk:
    """One piece of evidence. `text` is the indexed document -- chunk prose for
    text, the figure description for images. Point 13 routes on `type`."""

    type: str
    text: str
    distance: float
    subject: str
    chapter_number: int
    chapter_title: str
    section: Optional[str]
    page_start: int
    page_end: int
    image_path: Optional[str]
    is_decorative: bool

    @property
    def citation(self):
        pages = (f"page {self.page_start}" if self.page_start == self.page_end
                 else f"pages {self.page_start}-{self.page_end}")
        where = f"Chapter {self.chapter_number}: {self.chapter_title}"
        if self.type == "image":
            return f"{where}, figure on {pages}"
        return f"{where}" + (f", '{self.section}'" if self.section else "") + f", {pages}"

    @classmethod
    def from_chroma(cls, document, metadata, distance):
        return cls(
            type=metadata.get("type", "text"),
            text=document,
            distance=distance,
            subject=metadata.get("subject", ""),
            chapter_number=metadata.get("chapter_number", 0),
            chapter_title=metadata.get("chapter_title", ""),
            section=metadata.get("section"),
            page_start=metadata.get("page_start", 0),
            page_end=metadata.get("page_end", 0),
            image_path=metadata.get("image_path"),
            is_decorative=bool(metadata.get("is_decorative", False)),
        )


def build_where(chapter=None, subject=None, types=None, include_decorative=False):
    """Chroma needs a bare dict for one condition and $and for several."""
    conditions = []
    if chapter is not None:
        conditions.append({"chapter_number": chapter})
    if subject:
        conditions.append({"subject": subject})
    if types:
        conditions.append({"type": types[0]} if len(types) == 1
                          else {"type": {"$in": list(types)}})
    if not include_decorative:
        conditions.append({"is_decorative": False})

    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


class Retriever:
    def __init__(self, collection_name=COLLECTION_NAME, model_name=EMBEDDING_MODEL):
        client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
        self.collection = client.get_collection(collection_name)
        self.model = SentenceTransformer(model_name)

    def _query(self, embedding, k, where):
        result = self.collection.query(
            query_embeddings=embedding,
            n_results=k,
            **({"where": where} if where else {}),
        )
        # Chroma nests results one level per query; we only ever send one.
        return [
            RetrievedChunk.from_chroma(doc, meta, dist)
            for doc, meta, dist in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def retrieve(self, question, k=5, chapter=None, subject=None, types=None,
                 include_decorative=False, balance=True, min_per_type=1):
        """Return up to k chunks. With `balance` (the default) each modality is
        guaranteed `min_per_type` slots before the rest are filled by distance.

        Without it, image chunks crowd out text: a figure is indexed by a short
        caption while a text chunk is ~600 characters, and on a short question
        the short string wins on cosine distance almost every time. A purely
        top-k query for "why do we need to eat food?" returned three captions
        and no prose -- which would also leave point 13 with nothing to route to.
        """
        embedding = self.model.encode([question], normalize_embeddings=True).tolist()

        # An explicit modality filter means the caller wants exactly that.
        if types or not balance:
            where = build_where(chapter, subject, types, include_decorative)
            return self._query(embedding, k, where)

        pools = {
            modality: self._query(
                embedding, k, build_where(chapter, subject, [modality], include_decorative)
            )
            for modality in ("text", "image")
        }

        selected, seen = [], set()

        def take(chunk):
            # Deduplicate on the indexed text, not the image path. NCERT splits
            # one logical figure across several embedded images that inherit the
            # same caption, so a plain top-k spends every slot on identical
            # results -- "what materials are attracted by a magnet?" returned
            # Fig. 4.3 three times at the same distance. Identical text is
            # indistinguishable to the retriever anyway, so keep the first.
            key = (chunk.type, chunk.text.strip())
            if key in seen:
                return False
            seen.add(key)
            selected.append(chunk)
            return True

        for pool in pools.values():
            for chunk in pool[:min_per_type]:
                take(chunk)

        remainder = sorted(
            (c for pool in pools.values() for c in pool),
            key=lambda c: c.distance,
        )
        for chunk in remainder:
            if len(selected) >= k:
                break
            take(chunk)

        return sorted(selected, key=lambda c: c.distance)[:k]


def main():
    parser = argparse.ArgumentParser(description="Retrieve evidence for a question.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--chapter", type=int)
    parser.add_argument("--subject")
    parser.add_argument("--type", dest="types", action="append",
                        choices=["text", "image"],
                        help="restrict modality; repeatable")
    parser.add_argument("--include-decorative", action="store_true",
                        help="also return banners/QR codes flagged by point 8")
    args = parser.parse_args()

    retriever = Retriever()
    chunks = retriever.retrieve(
        args.question, k=args.k, chapter=args.chapter, subject=args.subject,
        types=args.types, include_decorative=args.include_decorative,
    )

    print(f"\nQ: {args.question}")
    if not chunks:
        print("  no matching evidence")
        return

    for rank, chunk in enumerate(chunks, start=1):
        print(f"\n[{rank}] {chunk.type}  distance={chunk.distance:.3f}")
        print(f"    {chunk.citation}")
        if chunk.image_path:
            print(f"    image: {chunk.image_path}")
        print(f"    {chunk.text[:240]}")


if __name__ == "__main__":
    main()
