"""
Phase 1, Point 8: Build a caption/description for each image.

Runs every extracted figure through a vision-language model once, offline, and
writes the generated text back into the image manifest as a `description`
field -- which `embed_images.py` (Phase 2, point 10) already prefers over the
proximity-matched PDF `caption`. This is what makes diagram content findable by
text search and closes the recall gap for figures that have no printed caption.

Backends:
  qwen2-vl  (default) Qwen2-VL-2B-Instruct -- the Phase 0 primary choice; needs
            a GPU to be practical (Colab T4 is the target).
  blip      Salesforce BLIP-base captioning -- small enough to run on CPU. Use
            it to smoke-test the pipeline locally; its captions are noticeably
            weaker and are not a substitute for a real run.

The job is resumable: figures that already have a description are skipped
unless --overwrite is passed, so a long run that dies partway can be resumed
without re-paying for completed work.

    python src/caption_images.py                      # all figures, qwen2-vl
    python src/caption_images.py --backend blip --limit 3
"""

import argparse
import json
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = PROJECT_ROOT / "data" / "extracted_images"

# Two things this prompt is deliberately shaped around, both observed in real
# Qwen2-VL output on this textbook:
#   - Naming the textbook up front made the model open every answer by restating
#     it, putting an identical prefix on all descriptions and blunting the
#     embeddings. The framing is therefore stated as an instruction, not context.
#   - NCERT pages carry decorative furniture (torn-paper banners, QR codes,
#     borders). Asked to describe those, the model invents pedagogical purpose --
#     a blue banner became "used to illustrate tear resistance." Flagging them
#     lets retrieval filter them instead of competing with real diagrams.
CAPTION_PROMPT = (
    "Analyse this image from a school textbook and reply in exactly this format:\n"
    "CATEGORY: <instructional or decorative>\n"
    "DESCRIPTION: <2-3 sentences>\n\n"
    "Use CATEGORY decorative for page furniture -- a background texture, colour "
    "banner, border, logo, or QR code -- and instructional for anything with "
    "teachable content, including photographs and illustrations of real subjects.\n"
    "For DESCRIPTION state only what is visible: what is shown, any labelled "
    "parts, and any visible text quoted exactly. Do not guess at the image's "
    "purpose or educational meaning. Write a description even when the category "
    "is decorative."
)


class Qwen2VLBackend:
    """Phase 0 primary choice. Loads in bfloat16 on GPU; usable on CPU only for
    a handful of images."""

    name = "qwen2-vl"
    model_id = "Qwen/Qwen2-VL-2B-Instruct"

    def __init__(self):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=dtype
        ).to(self.device)
        self.model.eval()

    def describe(self, image):
        messages = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": CAPTION_PROMPT}],
        }]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.device)

        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)

        trimmed = generated[0][inputs["input_ids"].shape[1]:]
        return self.processor.decode(trimmed, skip_special_tokens=True).strip()


class BlipBackend:
    """CPU-viable smoke test. Produces short generic captions -- good enough to
    prove the plumbing, not good enough for the benchmark."""

    name = "blip"
    model_id = "Salesforce/blip-image-captioning-base"

    def __init__(self):
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = BlipProcessor.from_pretrained(self.model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(self.model_id).to(self.device)
        self.model.eval()

    def describe(self, image):
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=40)
        return self.processor.decode(generated[0], skip_special_tokens=True).strip()


BACKENDS = {"qwen2-vl": Qwen2VLBackend, "blip": BlipBackend}


def parse_caption_response(raw):
    """Split the model's structured reply into (description, is_decorative).

    A 2B model does not always honour the format, so an unparseable reply falls
    back to using the whole response as the description -- a malformed
    description still beats none. Earlier prompt wording that asked for a bare
    marker word instead of this two-field format made the model collapse to
    one-word answers, which is why the format is explicit.
    """
    category, description_parts = None, []
    capturing = False

    for line in raw.splitlines():
        stripped = line.strip()
        upper = stripped.upper()
        if upper.startswith("CATEGORY:"):
            category = stripped.split(":", 1)[1].strip().lower()
            capturing = False
        elif upper.startswith("DESCRIPTION:"):
            description_parts.append(stripped.split(":", 1)[1].strip())
            capturing = True
        elif capturing and stripped:
            description_parts.append(stripped)

    description = " ".join(p for p in description_parts if p).strip()
    if not description:
        description = raw.strip()

    return description, category == "decorative"


def resolve_image_path(stored_path):
    """Manifests may have been written on Windows with backslash separators. On
    Linux those are filename characters, not separators, so every lookup would
    miss -- normalise before resolving."""
    return PROJECT_ROOT / Path(stored_path.replace("\\", "/"))


def load_manifest(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_manifest(path, records):
    """Rewrite atomically -- a long captioning run should not be able to
    truncate the manifest if it is interrupted mid-write."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def caption_manifest(manifest_path, backend, limit=None, overwrite=False,
                     only_uncaptioned=False, save_every=5):
    records = load_manifest(manifest_path)

    pending = [
        r for r in records
        if overwrite or not (r.get("description") or "").strip()
    ]
    # Figures with no printed caption are entirely absent from the index, so
    # describing them buys coverage; re-describing an already-captioned figure
    # only upgrades text that already works. On a slow CPU run that ordering
    # matters, so allow restricting the job to the invisible ones.
    if only_uncaptioned:
        pending = [r for r in pending if not (r.get("caption") or "").strip()]
    if limit:
        pending = pending[:limit]

    if not pending:
        print(f"[{manifest_path.name}] all figures already described -- nothing to do")
        return 0

    print(f"[{manifest_path.name}] describing {len(pending)} of {len(records)} figures "
          f"using {backend.name} on {backend.device}")

    done = 0
    for record in pending:
        image_path = resolve_image_path(record["image_path"])
        if not image_path.exists():
            print(f"  [warn] missing image file, skipping: {record['image_path']}")
            continue

        try:
            with Image.open(image_path) as img:
                raw = backend.describe(img.convert("RGB"))
        except Exception as exc:
            print(f"  [warn] failed on {image_path.name}: {exc}")
            continue

        description, is_decorative = parse_caption_response(raw)
        record["description"] = description
        record["description_model"] = backend.model_id
        # Flagged rather than dropped: the decorative/instructional line is a
        # judgement call (a scenic photo illustrating "regions of Earth" is
        # arguable either way), so keep it indexed and let retrieval filter.
        record["is_decorative"] = is_decorative
        done += 1
        print(f"  [{done}/{len(pending)}] {image_path.name}: {description[:90]}")

        if done % save_every == 0:
            save_manifest(manifest_path, records)

    save_manifest(manifest_path, records)
    return done


def main():
    parser = argparse.ArgumentParser(description="Generate VLM descriptions for extracted figures.")
    parser.add_argument("--backend", choices=sorted(BACKENDS), default="qwen2-vl")
    parser.add_argument("--limit", type=int, help="only describe the first N pending figures")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-describe figures that already have a description")
    parser.add_argument("--only-uncaptioned", action="store_true",
                        help="only describe figures with no printed caption -- these "
                             "are the ones currently missing from the index")
    args = parser.parse_args()

    manifests = sorted(IMAGE_DIR.glob("*_images.jsonl"))
    if not manifests:
        print("No image manifests found -- run extract_images.py first")
        return

    backend = BACKENDS[args.backend]()

    total = 0
    for manifest_path in manifests:
        total += caption_manifest(
            manifest_path, backend, limit=args.limit, overwrite=args.overwrite,
            only_uncaptioned=args.only_uncaptioned,
        )

    print(f"\nDescribed {total} figure(s). "
          f"Re-run src/build_vector_store.py to index them.")


if __name__ == "__main__":
    main()
