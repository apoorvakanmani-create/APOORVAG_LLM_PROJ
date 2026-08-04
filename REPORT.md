# A Multimodal RAG Tutor for NCERT Class 6 Science, and What Its Evaluation Revealed

**Draft — Phase 7, point 27.** Every figure below was read from the repository, not
recalled. Section 8 lists what this study cannot yet claim.

---

## 1. What was built

A retrieval-augmented tutor over the NCERT Class 6 Science textbook *Curiosity*
(all 12 chapters, 254 pages), able to answer text and figure-grounded questions,
decline out-of-syllabus questions, and generate practice items.

| Component | Implementation |
|---|---|
| Ingestion | PyMuPDF; section-aware chunking; figure extraction with background removal |
| Figure descriptions | Qwen2-VL-2B, offline, one pass |
| Index | One Chroma collection, `type` field separating text and image records |
| Retrieval | all-MiniLM-L6-v2, modality-balanced, deduplicated |
| Answering | Qwen2-VL-2B for both routes; citations attached from metadata |
| Guardrail | Two-stage: distance threshold, then lexical gate in the overlap band |
| Quiz agent | Per-item generation with source-quality and option-set validation |
| Evaluation | Custom rubrics, LLM-as-judge harness, benchmark runner, report generator |
| Demo | Flask UI: ask, cite, refuse, quiz |

**Corpus:** 433 chunks (415 indexed), 595 figures (443 with printed captions, 152
with model-generated descriptions), **1,010 indexed records**.

**Scope decision:** Science only. Social Science was in the proposal and is
deliberately excluded, so all results describe one subject.

---

## 2. Headline result

On a 39-question gold set, answers were scored by reading each against its
reference:

| Track | n | Correct | Partial | Wrong |
|---|---:|---:|---:|---:|
| Text | 30 | 13 (43%) | 4 | 13 |
| Diagram | 9 | 4 (44%) | 1 | 4 |
| **Overall** | **39** | **17 (44%)** | 5 | 17 |

39/39 answered, **0 refusals**, 32 minutes on CPU (median 41 s/answer).

**The diagram track did not underperform the text track (44% vs 43%).** The
proposal predicted it would. On this sample it did not — though n=9 is thin and
this should be treated as a null result, not a positive finding.

---

## 3. The central finding: fluency decouples from correctness

Two independent rater sets scored the same 20 answers on four rubric dimensions:

| Dimension | Model rater | Human rater |
|---|---:|---:|
| Factual correctness | **2.85** | 3.80 |
| Syllabus groundedness | 3.10 | 3.85 |
| Pedagogical clarity | **3.65** | 3.80 |
| Completeness | 2.85 | 3.75 |

The model rater put **clarity (3.65) nearly a full point above correctness
(2.85)**. The system writes like a competent tutor and is wrong about 56% of the
time. For a children's tool this is the worst available failure profile: fluent,
confident, cited, and incorrect.

Concretely — *"Reshma has trouble seeing in dim light… she is suffering from a
deficiency disease called **myopia**"* (correct answer: night blindness) reads
perfectly well and carries a real chapter citation.

**This drove a design decision.** The demo UI displays measured accuracy on every
screen and states that a citation indicates *where the system looked*, not that
the answer is right. A clean tutor interface would have made these errors harder,
not easier, to catch.

---

## 4. Where the 2B model fails specifically

Not uniform inaccuracy — three distinct, reproducible failure modes.

**4.1 Binary verdicts, despite correct reasoning.** 4 of 7 true/false items wrong,
two self-contradicting within one answer:

> *"True or false: like poles of a magnet repel each other?"*
> → **"True. Similar poles of a magnet attract each other."**

> *"True or false: a magnet can be broken to obtain a single pole?"*
> → **"True. When you break a magnet, both poles will still exist in pairs."**

The second explanation is *correct* — which is precisely why the verdict should be
False. The model holds the physics and fails to map it onto a binary judgement.
This is a sharper claim than "small models are inaccurate", and it suggests
true/false items are a disproportionately weak format for models of this size.

**4.2 Vision errors that survive correct retrieval.** Given the correct
photograph of a rhododendron in bloom, the model answered *"a wind turbine, which
is a type of wind energy Converter… in cartoon style."* Not a retrieval failure —
the image was pinned and verified.

**4.3 Persona collapse.** One answer: *"I don't know… I am just a text-based AI
assistant."* Unacceptable in a tool aimed at 11-year-olds.

---

## 5. Evaluation findings that generalise beyond this system

These are the study's transferable contributions.

### 5.1 Retrieving the figure is a major, separable error source

Diagram questions were initially answered with a figure chosen by similarity to
the question text. Measured against the figure each question was *about*:

| | Correct figure supplied | Answers correct |
|---|---:|---:|
| Figure retrieved by similarity | **1 / 9** | ~2 / 9 |
| Figure pinned to the question | **9 / 9** | ~4 / 9 |

The cause: *"What kind of natural region is shown in this photograph?"* does not
identify which photograph. Retrieval returned the mountain image for the desert
and coast questions, and the model described the mountain correctly each time.

**Reported diagram accuracy roughly doubled from a harness change, not a model
change.** Any multimodal RAG evaluation that retrieves the figure is partly
measuring retrieval; the two error sources must be separated and reported apart.

### 5.2 A distance-threshold guardrail looks far better on synthetic probes

An initial probe set gave a clean separation — in-corpus 0.266–0.986,
off-syllabus 1.141–1.673 — implying a threshold could separate them perfectly.

Run against questions harvested from the textbook itself, the same guardrail had a
**19% false-refusal rate**. The failures were narrative questions such as *"Why
did the doctor give calcium tablets to Gourav?"* (distance 1.315): almost no
science keywords, so poor embedding regardless of retrieval quality. The original
probes contained only self-contained questions like *"what is a habitat?"*

With those added, the distributions **overlap** (in-corpus reaching 1.385,
off-syllabus starting at 1.106) and no single threshold is correct. A cheap
lexical-overlap gate applied only inside the overlap band restored in-corpus
acceptance to 20/20 while still refusing 11/13 off-syllabus questions.

**Transferable lesson: self-authored probe sets systematically overstate guardrail
recall.** Probes must include the awkward phrasings real material contains.

### 5.3 Output validation recovers more than prompt engineering

Quiz generation, three conditions, same seed and model:

| Condition | Items | Usable |
|---|---:|---:|
| Unfiltered | 5 | ~1 |
| + source-quality filter | 5 | ~2 |
| + option-set validation | 4 | **3** |

The filter removed sources that were table-label fragments (from which the model
invented content wholesale). Validation caught duplicate MCQ distractors and
yes/no questions padded to four options. Rejecting bad items beat trying to prompt
them away — but neither fixed factual errors in short answers, which have no
structure to validate.

### 5.4 Evaluation questions harvested from an indexed corpus leak

Questions were harvested from the textbook's own exercise sections, which were
also indexed. Questions therefore retrieved **themselves at distance ~1e-13**, and
the model, handed an exercise list as evidence, continued the pattern — two
answers came back as lists of further questions. Excluding 18 exercise chunks from
the index fixed it (distances moved from ~0 to 0.79–0.85).

Note the asymmetry that caused a second bug: exercise sections must be excluded
from the **index** but retained in the guardrail's **vocabulary**, since they are
legitimate textbook wording. Conflating the two dropped "Gourav" and "tablets"
from the vocabulary and re-broke the lexical gate.

---

## 6. LLM-as-judge: harness complete, statistic outstanding

The judge implements four rubrics with 1–5 anchors and four safeguards enforced in
code, not documentation:

1. **The judge cannot be the generator** — raises `SelfJudgingError`.
2. **Gold-relative dimensions are withheld** when no reference answer exists,
   rather than guessed.
3. **Refusals are graded against scope**, so a correct refusal is not scored as a
   bad answer.
4. **Omitted scores stay unset**, never defaulted to a middle value.

**No valid judge run has been performed.** A judge must differ from the generator;
the only locally available model is the generator, so this requires an API-based
judge that was not configured. Every score produced so far comes from a stub
returning fixed constants, and the report generator stamps a warning into any
report built from stub scores.

**Point 24 (judge-vs-human correlation) therefore has no statistic.** It runs end
to end on 20 human-rated items and returns `n/a` for Pearson and Spearman, because
a zero-variance series correlates with nothing. Two blockers, in order:

1. **No varying judge scores** — nothing can be correlated regardless of ratings.
2. **Low human rating spread** — 17 of 20 items scored exactly 4 on factual
   correctness (σ=0.51), which would destabilise even a perfect judge.

The human correctness mean (3.80/5) is also inconsistent with measured accuracy
(44%), including 4/5 scores on answers that contradict their reference. A focused
re-rating instrument was prepared; the ratings were retained unchanged by
decision, so **the human figures in §3 should be read as indicative only.**

---

## 7. Reproducibility note

Answers changed between runs under greedy decoding: one question was answered
*"scurvy"* in one run and *"myopia"* in another. The decoding was deterministic;
the **index had been rebuilt**, changing retrieved context. In a RAG system,
reproducibility is a property of the index as much as of the decoder, and index
state must be versioned alongside model and seed.

---

## 8. What this study does not claim

- **No judge-validated scores.** All rubric numbers are from human or model
  raters, not the LLM judge. Point 24 is unfinished.
- **82% of gold answers are model-drafted** (32 of 39), tagged
  `NEEDS_HUMAN_VERIFICATION`. This is **not** a hand-authored benchmark as the
  proposal specified.
- **39 gold answers, not 150–200.** Of 115 harvested questions, 39 were dropped:
  15 as non-questions, 24 because the figure, table or option list they depend on
  was lost in PDF extraction.
- **n=9 on the diagram track.** The "diagrams are not worse" result is weak.
- **Two gold answers may themselves be wrong** (`dia-04-003`, `dia-04-004`) —
  drafted from figures too low-resolution to identify with confidence.
- **Human ratings do not discriminate** (§6), so §3's human column is indicative.
- **Science only**; no Social Science, no cross-subject claim.
- **One generator only.** The GPT-4o-mini upper-bound baseline in the plan was
  never run, so there is no primary-vs-baseline comparison.
- **Accuracy scored by one reader**, not blind or multiply-rated.

---

## 9. What would most improve this

1. **Configure an API judge** — unblocks §6 entirely and is a single environment
   variable.
2. **Run the GPT-4o-mini baseline** — the plan's headline comparison, and the
   evidence in §4 suggests the quiz and answer paths specifically need it.
3. **Human-verify a sample of the 32 drafted gold answers** — roughly 30 minutes
   converts the set from "model-drafted" to "model-drafted, human-verified".
4. **Re-rate the disputed items** so §6's correlation can be computed.
5. **Author the 37 remaining diagram questions** to lift the diagram track above
   anecdote.

---

## Appendix: artifacts

| Path | Contents |
|---|---|
| `results/answers_v2.jsonl` | 39 answers, full retrieval context |
| `results/answers_qwen_unpinned.jsonl` | pre-fix run, for the §5.1 ablation |
| `results/answers_diagram_pinned.jsonl` | pinned-figure re-run |
| `results/quiz_ch4{_baseline_unfiltered,,_validated}.json` | §5.3 three-point ablation |
| `results/benchmark.md` | generated results table (stub-judged; carries a warning) |
| `eval_set/eval_questions.jsonl` | 115 items with provenance and drop reasons |
| `eval_set/scope_probes.json` | 4 labelled probe groups incl. narrative questions |
| `eval_set/{human,model}_ratings.jsonl` | rater sets, model set tagged not-human |
