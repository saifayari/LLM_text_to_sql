# FP16 vs GGUF Q4_K_M — comparison report

Date: 2026-11-30. Model: `Qwen2.5-Coder-1.5B` + SQL LoRA (200 steps), merged to
fp16 HF. No retraining was performed for this comparison. The same 300 held-out
examples (`data/processed/test.jsonl`), the same `finetuned` prompt, greedy
decoding (`temperature=0`, `max_tokens=256`), and the same guardrails / SQLite
sandbox were used for both runs.

## Setup

| | HF fp16 (reference) | GGUF Q4_K_M |
| --- | --- | --- |
| Model | `out/qwen2.5-coder-1.5b-sql-merged` | `out/gguf/qwen2.5-coder-1.5b-sql-q4_k_m.gguf` |
| Runtime | `transformers` + CUDA, `dtype=float16`, SDPA | `llama-cpp-python 0.3.2`, CPU |
| Hardware | NVIDIA GTX 1650 (4 GB) | 6 cores / 12 threads, `n_threads=12` |
| Context | 2048 | 2048 |
| Test set | 300 examples | 300 examples |

The latency comparison spans different hardware by necessity (the 1.5B fp16
model needs the GPU; the quantized model is CPU-deployed). The same-CPU
FP16-GGUF vs Q4_K_M benchmark below isolates the quantization effect.

## 300-example metrics

| Metric | HF fp16 (GPU) | GGUF Q4_K_M (CPU) | Δ |
| --- | ---: | ---: | ---: |
| Execution accuracy | 85.33% | **83.67%** | −1.67 pts |
| Execution accuracy on gold-executable | 85.91% | **84.23%** | −1.68 pts |
| Exact match | 76.00% | **75.67%** | −0.33 pts |
| Valid SQL rate | 98.33% | **97.67%** | −0.67 pts |
| Hallucinated identifier rate | 1.00% | **0.67%** | −0.33 pts |
| Error rate | 1.00% | 1.00% | 0.00 pts |
| Mean latency | 3947.9 ms | **1498.8 ms** | −62.0% (2.63× faster) |
| Median latency | 3864.7 ms | **1373.9 ms** | −64.4% (2.81× faster) |

Both runs have `gold_executable = 298/300`: two gold queries are invalid by
dataset defect (missing `mailshot_customers.outcome_code`; unparseable
`18-49` DDL). Those two examples fail for both models and are not caused by
quantization.

## Size

| Artifact | Bytes | Size | Relative |
| --- | ---: | ---: | ---: |
| HF fp16 `model.safetensors` | 3,087,466,808 | 2.875 GiB | 1.00× |
| GGUF fp16 (intermediate) | 3,093,668,896 | 2.881 GiB | 1.00× |
| **GGUF Q4_K_M** | **986,048,032** | **0.918 GiB** | **0.319×** |

Q4_K_M is **3.14× smaller** than the fp16 GGUF and 31.9% of the HF
safetensors size.

## Same-CPU quantization benchmark (50 examples)

`eval/benchmark_quant.py`, both GGUFs on CPU, `n_ctx=2048`, `n_threads=12`,
greedy, same prompt and sandbox.

| Quantization | Size (MiB) | tokens/s | Mean latency | Median latency | Exec acc | Exact match | Valid SQL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 GGUF | 2950.4 | 4.87 | 4747.2 ms | 4575.2 ms | 80.0% | 80.0% | 96.0% |
| **Q4_K_M** | **940.4** | **12.33** | **1867.7 ms** | **1552.9 ms** | **80.0%** | **82.0%** | **96.0%** |

On identical hardware, Q4_K_M gives **2.53× more tokens/s**, **2.54× lower
mean latency**, and **3.14× smaller files**, with the same execution accuracy
on this 50-example subset (the subset is the first 50 test examples, fixed for
both models).

## Per-example agreement (300 examples)

| Outcome | Count | Share |
| --- | ---: | ---: |
| Both correct | 246 | 82.00% |
| HF correct, GGUF wrong | 10 | 3.33% |
| GGUF correct, HF wrong | 5 | 1.67% |
| Both wrong | 39 | 13.00% |

Exact-match agreement: 215 both exact, 13 HF-only exact, 12 GGUF-only exact.
The net execution-accuracy loss (−5 examples) is smaller than the number of
individual flips (15), because Q4_K_M also fixes 5 fp16 mistakes.

## Failure analysis

### Regressions introduced by Q4_K_M (10 examples)

The dominant new failure mode is **loss of literal fidelity** in string
comparisons, mostly values that look numeric:

| ID | Gold predicate | Q4_K_M prediction | Outcome |
| --- | --- | --- | --- |
| `test_018561` | `percentage = "50.00%"` | `percentage = 50.00` | valid, wrong result |
| `test_060218` | `attendance = "35,763"` | `attendance = 35 OFFSET 763` | valid, wrong result |
| `test_038647` | `year__ceremony_ = "1998 (71st)"` | `year__ceremony_ = 1998 (71st)` | invalid SQL |
| `test_040133` | `conversions = "26,333"` | `conversions = 26,333` | invalid SQL |
| `test_005727` | `colors = "Maroon and White"` | `colors = "maroon and white"` | valid, wrong result |
| `test_030324` | `college_junior_club_team = "Brandon Wheat Kings (WCHL)"` | `... "(Wchl)"` | valid, wrong result |
| `test_035138` | `player = "Kevin-Prince Boateng"` | `player = "Kevin Prince Boateng"` | valid, wrong result |
| `test_045444` | `bob_dole = "26%" AND george_hw_bush = "47%"` | `bob_dole = 26 AND george_hw_bush = 47` | valid, wrong result |

The rest of the regressions are the same pattern (case changes or dropped
hyphens in literals). The guardrails accept these queries because they are
syntactically valid SQLite; the failure is semantic, not a safety failure.

### Regressions fixed by Q4_K_M (5 examples)

The fp16 model paraphrased these values; Q4_K_M copied them correctly:

| ID | fp16 mistake | Q4_K_M |
| --- | --- | --- |
| `test_000040` | `SELECT COUNT(student_id) ...` | `SELECT student_id ...` (matches gold) |
| `test_004671` | `"Cal03 / 0091037137333"` | `"CAL03 / 0091037137333"` (matches gold) |
| `test_010016` | `stage = "stage 3"` | `stage = 3` (matches gold) |
| `test_017772` | `week = "week 14"` | `week = "14"` (matches gold) |
| `test_030491` | split `"Billy Meredith" AND category = "Articles with hCards"` | full literal `"Billy Meredith Category:Articles with hCards"` |

### Invalid SQL in the Q4_K_M run (7 examples)

Five are the literal-quoting failures above (`038647`, `040133`, `053943`,
`052695`, plus `054922` with `152.0e`). Two are gold-side dataset defects
(`002677` missing column, `059567` unparseable `18-49`), which also fail for
the fp16 model.

## Conclusion

Q4_K_M keeps the fine-tuned model within **1.7 execution-accuracy points** of
fp16 (83.67% vs 85.33%) while being **3.14× smaller** and, on the same CPU,
**2.53× faster** in tokens/s. The accuracy cost is concentrated in exact
copying of numeric-looking string literals, not in SQL structure or safety.
For CPU deployment this is a favorable trade-off; keeping fp16 is preferable
only when literal exactness on such values is critical.

## Reproduction

```powershell
cd text2sql

# 300-example GGUF evaluation (separate results dir; does not overwrite HF results)
.\.venv-app\Scripts\python.exe eval\evaluate.py `
  --configs fine_tuned_zero_shot --model-kind gguf `
  --gguf-model out\gguf\qwen2.5-coder-1.5b-sql-q4_k_m.gguf `
  --device cpu --max-examples 300 --n-threads 12 `
  --results-dir results\gguf_q4_k_m

# same-CPU FP16 vs Q4_K_M benchmark (50 examples)
.\.venv-app\Scripts\python.exe eval\benchmark_quant.py `
  --fp16-model out\gguf\qwen2.5-coder-1.5b-sql-f16.gguf `
  --q4-model out\gguf\qwen2.5-coder-1.5b-sql-q4_k_m.gguf `
  --max-examples 50 --mode finetuned --n-threads 12 --results-dir results
```

Raw artifacts:

* `results/gguf_q4_k_m/fine_tuned_zero_shot.json` (per-example metrics)
* `results/gguf_q4_k_m/eval_summary.md`, `summary.csv`, `charts/`
* `results/quantization_benchmark.{json,csv,md}`
* `results/fine_tuned_zero_shot.json` (fp16 reference, unchanged)
* Conversion commands/hashes: `train/gguf_conversion_log.md`

Note: the GGUF summary JSON reports `"model_kind": "auto"` because that field
comes from the evaluation config, not the CLI override; the `"model"` field
points at the `.gguf` file and the run used `--model-kind gguf`.
