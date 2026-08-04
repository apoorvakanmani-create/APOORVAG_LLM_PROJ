# Benchmark results

Systems compared: **1** · answers judged: **33**

> 🚫 **NOT A MEASUREMENT.** These scores come from a stub judge (stub-judge), which returns fixed values to verify the pipeline runs. The numbers below are placeholders. Re-run `judge.py` with a real model — and one that is not the generator — before citing anything here.

## Text track

| System | n | Factual correctness | Syllabus groundedness | Pedagogical clarity | Completeness |
|---|---:|---:|---:|---:|---:|
| Qwen/Qwen2-VL-2B-Instruct | 24 | 3.00 | 4.00 | 3.00 | 2.00 |

## Diagram track

| System | n | Factual correctness | Syllabus groundedness | Pedagogical clarity | Completeness |
|---|---:|---:|---:|---:|---:|
| Qwen/Qwen2-VL-2B-Instruct | 9 | 3.00 | 4.00 | 3.00 | 2.00 |

## Guardrail

| System | refusals | correct | on in-scope item |
|---|---:|---:|---:|
| Qwen/Qwen2-VL-2B-Instruct | 0 | 0 | 0 |

## Notes

- Dashes mark dimensions with no scored items, not zeros.
- Tracks are reported separately by design: the proposal predicts the diagram track will underperform, and a combined mean would hide it.
- A refusal is graded against whether the question was in scope, so a correct refusal is not counted as a bad answer.
