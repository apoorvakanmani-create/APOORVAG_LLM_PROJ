# NCERT Class-6 Tutor — implementation

> **No textbook data is included in this repository.** The NCERT PDFs, extracted
> text, 595 extracted figures, vector index, evaluation questions and answer logs
> are all excluded, because NCERT's copyright notice prohibits redistribution.
> See **[DATA.md](DATA.md)** to regenerate everything from the official source,
> and **[REPORT.md](REPORT.md)** for findings.

## Structure (Phase 0, point 4)
```
data/raw_pdfs/        # official NCERT PDFs go here (science.pdf, social_science.pdf)
data/extracted_text/  # output of extract_text.py: one JSONL per subject
data/extracted_images/
data/vector_db/
eval_set/
results/
configs/chapter_manifest.json  # you fill this in from the PDF's table of contents
src/
```

## Run Phase 3, point 12 — retrieval
```bash
python src/retrieve.py "what materials are attracted by a magnet?"
python src/retrieve.py "how does a compass work?" --chapter 4 --k 3
python src/retrieve.py "what does a coast look like?" --type image
```
Embeds the question with the index's own model and returns top-k `RetrievedChunk`
objects (type, text, distance, chapter/section/page, `image_path`, `.citation`).
`Retriever` is importable — it is the entry point for points 13–15.

Three behaviours that exist because the naive version failed on real data:
- **Modality balancing** (default). A figure is indexed by a short caption while a
  text chunk is ~600 chars, so on a short question the caption wins on cosine
  distance nearly every time — a plain top-k for *"why do we need to eat food?"*
  returned three captions and no prose, leaving point 13 nothing to route to.
  Each modality now gets guaranteed slots. Pass `--type` to opt out.
- **Text-level dedup.** NCERT splits one logical figure across several embedded
  images that inherit the same caption; *"what materials are attracted by a
  magnet?"* returned Fig. 4.3 three times at an identical distance.
- **Decorative exclusion** (default) — banners and QR codes flagged by point 8.
  Note every record carries `is_decorative`, including text: Chroma only matches
  documents that *have* the key, so text-only queries returned zero results when
  the field lived on images alone.

## Run Phase 3, points 13–15 — the answering pipeline
```bash
python src/answer.py "why do we need to eat food?"
python src/answer.py "label the parts of a compass" --chapter 4
python src/answer.py "what is a habitat?" --backend stub      # no model needed
```
`Answerer` retrieves evidence, routes to the right model, generates a Class-6
answer, and attaches citations.

**Point 13 — routing.** The route follows the best evidence: a figure sends the
question *plus the actual image* to the VLM, prose goes to the text generator.
Two deliberate refinements:
- **Diagram wording overrides distance.** Point 15's own example ("Label the parts
  of the flower in Figure 7.2") is phrased so as to announce it is about a
  picture, which cosine distance cannot see — "label the parts of a compass"
  ranked the fragment *"between the magnet and the compass needle"* above the
  actual compass figures. When the wording is explicit **and** a figure is in the
  evidence, the figure wins. `result.routed_by` reports `distance` or
  `diagram_intent` so an override is never silent.
- **A figure whose file is missing degrades to the text route** using its
  description, rather than failing the question.

**Point 14 — generation.** Text context is supplied on *both* routes: answering a
diagram question from pixels alone discards the prose that explains the figure.
**Citations are attached by code, not written by the model** — a 2B model asked to
cite invents plausible chapter and figure numbers, so the model explains and the
citation comes from retrieval metadata. Every source line is verifiable by
construction.

**Point 15 — diagram Q&A** falls out of the image route: retrieve figure → load
image → VLM → explanation, cited to the figure's chapter and page.

Backends mirror `caption_images.py`: `qwen2-vl` (default; one model serves both
routes, which is what makes this fit a T4) and `stub` (no model — exercises
routing, prompt assembly and citations for free). On a GPU box, swap the text
route to Qwen2.5-7B-Instruct, the Phase 0 primary, for better prose.

## Run Phase 4, points 16–17 — the syllabus guardrail
```bash
python src/guardrail.py --calibrate        # re-derive the threshold from probes
python src/answer.py "how do I bake sourdough bread?"   # guardrail is ON by default
python src/answer.py "..." --no-guardrail  # bypass, for evaluation runs
```
On by default in `Answerer.answer()`, checked **before** generation — the point is
not to spend a model call inventing an answer we have no evidence for.

**The threshold is measured, not guessed.** `eval_set/scope_probes.json` holds
labelled probes; `--calibrate` scores them and reports separation, so the default
can be re-derived whenever the corpus or embedder changes. Measured on Science
ch1–5 with all-MiniLM-L6-v2:

| Group | n | Range | Result at 1.05 |
|---|---|---|---|
| in-corpus | 15 | 0.266 – 0.986 | **100% accepted** |
| off-syllabus | 12 | 1.141 – 1.673 | **100% refused** |
| in-syllabus, out-of-corpus | 5 | 0.915 – 1.388 | 4 refused, 1 leaked |

A clean **0.156 gap** separates the first two groups, so `DEFAULT_THRESHOLD = 1.05`
sits at its midpoint. Judged on the single best distance — requiring several close
chunks was rejected because a legitimate question can be answered by exactly one
figure caption.

**Why the refusal does not say "outside your Class-6 syllabus".** The corpus is 5
of 12 chapters, and the third probe group — real Class-6 science living in
chapters we have not ingested — straddles the boundary ("digestive system" 0.915,
"water cycle" 1.388). A distance threshold cannot tell *"not in my chapters"* from
*"not in your syllabus"*, and for the water cycle the latter is simply false. The
message names the chapters actually covered instead, which is accurate now and
stays accurate as more are added.

**Known leak:** "how does the human digestive system work?" scores 0.915 and is
accepted, then answered from the food chapter. Related, but not a real answer
about digestion. Ingesting the remaining chapters fixes this properly; tightening
the threshold to exclude it would start refusing valid in-corpus questions.

No second-stage LLM classifier. The plan offers one as optional; the threshold
already separates the unambiguous groups perfectly, so an extra inference call
per question would cost latency for no measured gain. The hook is documented in
`guardrail.py` if a future probe set shows overlap.

Borderline decisions (within ±0.08 of the threshold) are flagged in `--calibrate`
output and on `ScopeDecision.borderline`, so a marginal call is auditable rather
than looking as confident as a clear-cut one.

## Run Phase 5, points 18–20 — quiz / flashcard generator
```bash
python src/quiz.py --chapter 4 --mcq 3 --short 2 --flashcards 2 --diagram 2
python src/quiz.py --chapter 4 --backend stub --seed 7   # no model needed
```
Writes structured items to `results/quiz_ch<N>.json`: `kind`, `question`,
`answer`, `options`, `difficulty`, `source_type`, `source_citation`,
`source_section`, `image_path`.

**Not built on LangChain — a deliberate deviation.** The plan names LangChain
agents, but there is no agentic loop here: no tool selection, no planning, no
memory. The work is "select chapter content, call a model once per item, parse
the reply", which is direct code. The rest of this pipeline is framework-free, and
a large dependency wrapping one generation step adds version churn without making
anything clearer. `QuizGenerator` takes retriever and backend by injection, so a
LangChain wrapper is easy to add if the write-up wants one.

Two reliability decisions, both learned from point 8:
- **One model call per item.** Asked for a JSON array of ten items, a 2B model
  truncates or malforms it and the whole batch is lost. Per-item flat
  `FIELD: value` replies isolate failures. Malformed MCQs are **rejected, not
  repaired** — a broken question is worse than one fewer question.
- **Content is read straight from the store, not retrieved by similarity.** A quiz
  has no question to embed; a synthetic query would bias every item toward one
  corner of the chapter. Chunks are filtered by chapter then spread across
  distinct sections. Decorative figures are excluded from diagram questions.

Point 19's diagram items pass the **actual image** to the vision model — a question
written from the caption alone would not be a diagram question.

⚠️ `difficulty` is the **model's own guess**, not a measured property. Treat it as
a hint, not ground truth — relevant when Phase 6 reports per-difficulty results.

## Setup (Google Colab)
```python
!pip install -r requirements.txt
```
Upload/mount the two source PDFs into `data/raw_pdfs/`, then edit
`configs/chapter_manifest.json` with each chapter's number, title, and
1-indexed page range (from the textbook's table of contents).

## Run Phase 1, point 5 — text extraction
```bash
python src/extract_text.py
```
Produces `data/extracted_text/science.jsonl` and `social_science.jsonl`, one
record per paragraph:
```json
{"subject": "science", "chapter_number": 1, "chapter_title": "...", "section": "...", "page_number": 3, "text": "..."}
```

This is the input for Phase 1, point 6 (chunking by section).

## Run Phase 1, point 6 — chunking
```bash
python src/chunk_text.py
```
Groups paragraphs by (chapter, section) into `data/extracted_text/<subject>_chunks.jsonl` —
one chunk per concept, greedily packed under ~1200 chars without splitting a
paragraph, instead of a fixed character-count split.

## Run Phase 1, point 7 — image/diagram extraction
```bash
python src/extract_images.py
```
Extracts embedded figures per page via PyMuPDF into `data/extracted_images/<subject>/`,
plus a `data/extracted_images/<subject>_images.jsonl` manifest (`image_path`,
`width`/`height`, nearest-caption text, chapter/page metadata). Filters out:
- page template/background assets (the same image repeated across most pages)
- tiny icon/bullet fragments under 60px

Known limitation: on pages with several images side by side, the proximity-based
caption match occasionally pulls in an adjacent image's caption text when NCERT's
PDF merges two captions into one text block. This is a best-effort fallback —
Phase 1, point 8 (vision-model captioning) produces the real description per image
and supersedes this.

## Run Phase 1, point 8 — VLM image descriptions  ⚠️ run this on Colab
```bash
python src/caption_images.py                        # all figures, Qwen2-VL-2B
python src/caption_images.py --backend blip --limit 3   # small CPU smoke test
```
Runs each extracted figure through a vision-language model once, offline, and
writes a `description` back into `<subject>_images.jsonl`. `embed_images.py`
already prefers `description` over the printed `caption`, so re-running the
vector-store build afterward indexes figures that had no caption at all.

- **Needs a GPU to be practical.** Qwen2-VL-2B on a Colab T4 is the target; on
  CPU expect minutes per image.
- **`torchvision` is required, not optional** — Qwen2-VL's `AutoProcessor` loads
  a video processor that hard-requires it, and without it model loading fails
  with an `ImportError` that never mentions video.
- **Resumable** — already-described figures are skipped, so an interrupted run
  can be resumed without redoing work. Use `--overwrite` to force re-captioning.
- Writes the manifest atomically and checkpoints every 5 figures, so a crash
  mid-run cannot truncate it.

The model replies in a two-field `CATEGORY:` / `DESCRIPTION:` format, parsed into
`description` plus an `is_decorative` flag; an unparseable reply falls back to
using the whole response as the description. NCERT pages carry a lot of furniture
(torn-paper banners, QR codes, borders) and an unguided VLM invents pedagogical
purpose for it — one banner came back as "used to illustrate tear resistance".
Flagged figures stay indexed but are filterable, so they don't compete with real
diagrams:

```python
collection.get(where={"$and": [{"type": "image"}, {"is_decorative": False}]})
```

After running it, re-index:
```bash
python src/build_vector_store.py --reset
```

## Run Phase 2, points 9–11 — the multimodal vector store
```bash
python src/build_vector_store.py --reset
```
Builds both modalities into **one** persistent Chroma collection (`ncert_tutor`,
under `data/vector_db/`), then prints a per-type breakdown and runs filter
verification. Drop `--reset` to upsert incrementally instead of rebuilding.

The individual steps can also be run on their own:
```bash
python src/embed_text.py      # point 9  — text chunks  -> type: "text"
python src/embed_images.py    # point 10 — figures      -> type: "image"
```

**Point 9** embeds each chunk with `all-MiniLM-L6-v2` (small, CPU-friendly, leaves
T4 VRAM for the generator and VLM), carrying subject/chapter/section/page metadata.

**Point 10** takes the plan's recommended "embed the description" path rather than a
CLIP/ColPali image embedder — better for exam-style questions and no extra VRAM.
Each figure is indexed by the best text available: the point-8 vision `description`
if present, else the point-7 PDF `caption`, prefixed with chapter context so a bare
caption like "A Coast" still retrieves well. Each record keeps `image_path` so
Phase 3 can route an image hit to the VLM.

**Point 11** keeps both modalities in a single filterable collection distinguished
by `type`, so retrieval can pull mixed text+image evidence in one query — instead
of querying two indexes and merging scores that aren't comparable. Verified
filters: unfiltered, `type=text`, `type=image`, `chapter_number=N`.

### Scope decision: captioned figures only

The index deliberately covers **only figures that carry text** — a printed PDF
caption, or a point-8 vision description where one exists. Of 259 extracted
figures, **183 are indexed and 76 uncaptioned ones are excluded**; the build
reports the count as `[info]`, not a warning, because this is a choice rather
than an unfinished step.

Consequence worth stating plainly: the diagram track is evaluated over ~71% of
the book's figures. Uncaptioned figures are still extracted and on disk, so
running Phase 1, point 8 later generates descriptions and brings them in with no
re-extraction — just re-run the build.
