"""
Phase 1, Point 7: Extract images/diagrams.

For each chapter in the manifest, pulls embedded raster images per page via
PyMuPDF. Two kinds of non-figures get filtered out before saving:
  - page template/background assets: the exact same image (by content hash)
    repeated across most pages of the chapter.
  - tiny icon/bullet fragments below MIN_DIMENSION px.
Each remaining figure is paired with the nearest caption-like text block on
the page (by vertical proximity), and written to a manifest JSONL alongside
the saved image files.
"""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "configs" / "chapter_manifest.json"
IMAGE_DIR = PROJECT_ROOT / "data" / "extracted_images"

MIN_DIMENSION = 60       # px; drops icon/bullet/QR-fragment images
CAPTION_MAX_GAP = 40      # pt; how far below/above an image to look for a caption
CAPTION_MAX_CHARS = 150   # captions are short; longer text is body copy, not a caption


def load_manifest():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_text_blocks(page):
    """Text blocks with bbox, for caption proximity matching."""
    blocks = []
    for block in page.get_text("dict")["blocks"]:
        lines = block.get("lines", [])
        if not lines:
            continue
        text = " ".join(
            "".join(span["text"] for span in line.get("spans", [])) for line in lines
        ).strip()
        if text:
            blocks.append({"bbox": block["bbox"], "text": text})
    return blocks


def find_caption(image_bbox, text_blocks):
    """Nearest short text block below the image (falling back to above)."""
    ix0, iy0, ix1, iy1 = image_bbox

    def overlaps_x(bbox):
        bx0, _, bx1, _ = bbox
        return bx1 > ix0 and bx0 < ix1

    below = [
        b for b in text_blocks
        if overlaps_x(b["bbox"]) and 0 <= b["bbox"][1] - iy1 <= CAPTION_MAX_GAP
        and len(b["text"]) <= CAPTION_MAX_CHARS
    ]
    if below:
        return min(below, key=lambda b: b["bbox"][1] - iy1)["text"]

    above = [
        b for b in text_blocks
        if overlaps_x(b["bbox"]) and 0 <= iy0 - b["bbox"][3] <= CAPTION_MAX_GAP
        and len(b["text"]) <= CAPTION_MAX_CHARS
    ]
    if above:
        return min(above, key=lambda b: iy0 - b["bbox"][3])["text"]

    return None


def collect_page_images(doc, page_number):
    """Raw (xref, bbox, bytes, ext) for every embedded image on a page."""
    page = doc[page_number - 1]
    results = []
    for info in page.get_image_info(xrefs=True):
        xref = info.get("xref")
        if not xref:
            continue
        base = doc.extract_image(xref)
        results.append({
            "xref": xref,
            "bbox": info["bbox"],
            "width": base["width"],
            "height": base["height"],
            "bytes": base["image"],
            "ext": base["ext"],
        })
    return results


def drop_background_assets(all_images):
    """An image whose exact bytes repeat across most pages is a page
    template/watermark, not chapter content."""
    if not all_images:
        return all_images
    n_pages = len({img["page_number"] for img in all_images})
    threshold = max(2, math.ceil(n_pages * 0.5))
    hashes = Counter(img["hash"] for img in all_images)
    boilerplate = {h for h, count in hashes.items() if count >= threshold}
    return [img for img in all_images if img["hash"] not in boilerplate]


def resolve_chapter_pdf(config, chapter):
    """A chapter's own pdf_path wins; a subject-level path remains supported for
    a single combined book."""
    path = chapter.get("pdf_path") or config.get("pdf_path")
    return PROJECT_ROOT / path if path else None


def extract_subject(subject, config):
    subject_dir = IMAGE_DIR / subject
    subject_dir.mkdir(parents=True, exist_ok=True)

    figures = []
    for chapter in config.get("chapters", []):
        pdf_path = resolve_chapter_pdf(config, chapter)
        if pdf_path is None or not pdf_path.exists():
            print(f"[skip] {subject} chapter {chapter['chapter_number']}: "
                  f"PDF not found at {pdf_path}")
            continue

        doc = fitz.open(pdf_path)
        start = chapter.get("page_start", 1)
        end = min(chapter.get("page_end", len(doc)), len(doc))

        chapter_images = []
        for page_number in range(start, end + 1):
            text_blocks = get_text_blocks(doc[page_number - 1])
            for raw in collect_page_images(doc, page_number):
                if raw["width"] < MIN_DIMENSION or raw["height"] < MIN_DIMENSION:
                    continue
                chapter_images.append({
                    "chapter_number": chapter["chapter_number"],
                    "chapter_title": chapter["chapter_title"],
                    "page_number": page_number,
                    "hash": hashlib.sha1(raw["bytes"]).hexdigest(),
                    "caption": find_caption(raw["bbox"], text_blocks),
                    **raw,
                })
        doc.close()

        # Per chapter, for the same reason as the text pass: each chapter PDF is
        # its own document, and page numbers restart at 1 in every file, so a
        # subject-wide page count would make the repetition threshold meaningless.
        kept = drop_background_assets(chapter_images)
        print(f"[{subject}] ch{chapter['chapter_number']}: {len(kept)} figures "
              f"({len(chapter_images) - len(kept)} background/template dropped)")
        figures.extend(kept)

    records = []
    for idx, fig in enumerate(figures):
        filename = f"ch{fig['chapter_number']}_p{fig['page_number']}_img{idx}.{fig['ext']}"
        out_path = subject_dir / filename
        out_path.write_bytes(fig["bytes"])

        records.append({
            "subject": subject,
            "chapter_number": fig["chapter_number"],
            "chapter_title": fig["chapter_title"],
            "page_number": fig["page_number"],
            # POSIX separators: the manifest is written on Windows but consumed
            # on Colab/Linux, where a backslash is a filename character, not a
            # separator -- storing native paths silently breaks every lookup.
            "image_path": out_path.relative_to(PROJECT_ROOT).as_posix(),
            "width": fig["width"],
            "height": fig["height"],
            "caption": fig["caption"],
        })

    return records


"""Fields owned by Phase 1 point 8, not by extraction -- carried across a
re-extraction so VLM descriptions that cost GPU/CPU time are not thrown away by
re-running this script (e.g. to add more chapters)."""
CAPTIONING_FIELDS = ("description", "description_model", "is_decorative")


def preserve_captioning(subject, records):
    """Re-attach point-8 output from the previous manifest, matched on
    image_path. Extraction is otherwise destructive: it rewrites the manifest
    from the PDFs, and any descriptions already generated would be silently
    lost."""
    existing_path = IMAGE_DIR / f"{subject}_images.jsonl"
    if not existing_path.exists():
        return records, 0

    previous = {}
    with open(existing_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                old = json.loads(line)
            except ValueError:
                continue
            kept = {k: old[k] for k in CAPTIONING_FIELDS if k in old}
            if kept and old.get("image_path"):
                previous[old["image_path"]] = kept

    carried = 0
    for rec in records:
        kept = previous.get(rec["image_path"])
        if kept:
            rec.update(kept)
            carried += 1
    return records, carried


def main():
    manifest = load_manifest()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    for subject, config in manifest.items():
        if subject.startswith("_"):
            continue

        records = extract_subject(subject, config)
        if not records:
            continue

        records, carried = preserve_captioning(subject, records)
        if carried:
            print(f"[{subject}] carried forward {carried} existing VLM description(s)")

        out_path = IMAGE_DIR / f"{subject}_images.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f"[{subject}] wrote {len(records)} figures -> {out_path}")


if __name__ == "__main__":
    main()
