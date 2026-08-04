# Data: why it isn't here, and how to regenerate it

This repository contains **code and findings only**. None of the NCERT textbook
content is included — not the PDFs, not the extracted text, not the 595 extracted
figures, and not the derived index, evaluation set or answer logs.

## Why

NCERT's copyright notice permits downloading the textbooks for personal use and
reference, but states plainly:

> Republication of NCERT textbooks by any other individual or agency is strictly
> prohibited. No agency or individual may make electronic or print copies of
> these books and redistribute them in any form whatsoever.

Publishing the extracted text or figures here would be redistribution. So would
publishing the evaluation set (its questions are copied verbatim from the
textbook's exercise sections) or the answer logs (each record carries the
retrieved passages — roughly 65,000 characters of textbook prose across 39
records).

Excluding them costs nothing reproducible: everything is regenerable from the
official source in a few commands.

## How to regenerate

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Download the textbook**

Source: <https://ncert.nic.in/textbook.php> → Class VI → Science → *Curiosity*
(English). Chapter PDFs are served as `fecu1NN.pdf`, `NN` = `01`–`12`.

Save them as `data/raw_pdfs/science_ch1.pdf` … `science_ch12.pdf`. The paths are
declared in `configs/chapter_manifest.json`, which **is** in the repo — it holds
only chapter numbers, titles and file paths, no textbook content.

**3. Build the pipeline**

```bash
python src/extract_text.py        # -> data/extracted_text/science.jsonl
python src/chunk_text.py          # -> section-aware chunks
python src/extract_images.py      # -> data/extracted_images/ (595 figures)
python src/build_vector_store.py --reset   # -> data/vector_db (1,010 records)
```

Optional, needs a GPU to be practical:

```bash
python src/caption_images.py --backend qwen2-vl   # VLM descriptions for figures
```

**4. Rebuild the evaluation set**

```bash
python src/build_eval_set.py      # harvests questions from exercise sections
```

This regenerates the 115 question stubs. It does **not** regenerate gold
answers — those were authored by hand and by model draft, and are not published
here for the same copyright reason. `src/author_gold.py --export` produces the
worksheet for authoring them.

**5. Run the benchmark**

```bash
python src/run_benchmark.py --backend qwen2-vl
python src/judge.py --answers results/answers_qwen2-vl.jsonl --judge gpt-4o
python src/report.py --judged results/judged_qwen2-vl.jsonl
```

`judge.py` requires `OPENAI_API_KEY` in the environment and refuses to run when
the judge model matches the generator.

## Expected scale after regeneration

| Artefact | Count |
|---|---|
| Chapters | 12 (254 pages) |
| Paragraphs → chunks | 494 → 433 (415 indexed) |
| Figures extracted | 595 (~530 background/template images dropped) |
| Index records | 1,010 (415 text, 595 image) |
| Eval questions harvested | 115 |

Figures will not be byte-identical if NCERT reissues the PDFs, and VLM
descriptions vary with model version. Retrieval distances shift when the index is
rebuilt — see §7 of `REPORT.md`, which documents a case where that changed an
answer under greedy decoding.
