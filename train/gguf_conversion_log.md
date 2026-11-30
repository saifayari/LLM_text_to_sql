# GGUF conversion log — Qwen2.5-Coder-1.5B SQL (Q4_K_M)

Recorded 2026-11-30. This file documents the **exact** conversion performed on
the merged fine-tuned model. No retraining, no change to `config/train.yaml`,
and no modification of the merged HF folder, LoRA adapter, checkpoints, or the
existing `results/` artifacts.

## Why llama.cpp b3825 (and not the latest release)

The runtime used by the app and evaluator is `llama-cpp-python==0.3.2`
(vendored llama.cpp from late 2024). The latest llama.cpp release at conversion
time was v1.1.0 (2026), which risks writing GGUF metadata the older runtime
cannot read. **b3825** is contemporaneous with `llama-cpp-python 0.3.2`, so the
converted files are guaranteed to load with the pinned runtime.

Tooling was **not** installed into any virtual environment and no `PATH` change
was made. The converter runs with `PYTHONPATH` pointing at the b3825
`gguf-py` source; `tools/` is git-ignored.

## Environment

| Item | Value |
| --- | --- |
| OS | Windows (PowerShell) |
| CPU | 6 cores / 12 threads, AVX2 |
| Conversion env | `.venv-train` (Python 3.11, torch, transformers, sentencepiece) |
| Inference/eval env | `.venv-app` (`llama-cpp-python==0.3.2`, CPU) |
| llama.cpp | tag `b3825`, prebuilt `llama-b3825-bin-win-avx2-x64.zip` |
| GGUF helper | `gguf-py` at tag `b3825` (version `0.10.0`), used via `PYTHONPATH` |

Downloaded files (SHA-256):

| File | SHA-256 |
| --- | --- |
| `llama-b3825-bin-win-avx2-x64.zip` | `7BEF27BD9F261D027FE7F4DA9599685C5A976D974D215826F9A99EA7AF8F1E01` |
| `llama-b3825-src.zip` | `FE98466A14A9573A72EE77FB4543EB337C8A7952FD1764B624201F44967114A0` |

## Commands (run from `text2sql/`)

```powershell
# 1. Download prebuilt AVX2 binaries + matching source (converter + gguf-py).
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force tools\llama.cpp | Out-Null
Invoke-WebRequest `
  -Uri "https://github.com/ggml-org/llama.cpp/releases/download/b3825/llama-b3825-bin-win-avx2-x64.zip" `
  -OutFile "$env:TEMP\opencode\llama-b3825-avx2.zip"
Invoke-WebRequest `
  -Uri "https://github.com/ggml-org/llama.cpp/archive/refs/tags/b3825.zip" `
  -OutFile "$env:TEMP\opencode\llama-b3825-src.zip"

# 2. Extract (no system install, no PATH change).
Expand-Archive "$env:TEMP\opencode\llama-b3825-avx2.zip" -DestinationPath tools\llama.cpp\bin -Force
Expand-Archive "$env:TEMP\opencode\llama-b3825-src.zip"  -DestinationPath tools\llama.cpp\src -Force

# 3. Convert merged fp16 HF -> fp16 GGUF.
#    NOTE: the b3825 CLI takes the output via --outfile (not positionally).
New-Item -ItemType Directory -Force out\gguf | Out-Null
$env:PYTHONPATH = (Resolve-Path "tools\llama.cpp\src\llama.cpp-b3825\gguf-py").Path
.\.venv-train\Scripts\python.exe tools\llama.cpp\src\llama.cpp-b3825\convert_hf_to_gguf.py `
  out\qwen2.5-coder-1.5b-sql-merged `
  --outfile out\gguf\qwen2.5-coder-1.5b-sql-f16.gguf `
  --outtype f16

# 4. Quantize fp16 GGUF -> Q4_K_M (12 threads).
.\tools\llama.cpp\bin\llama-quantize.exe `
  out\gguf\qwen2.5-coder-1.5b-sql-f16.gguf `
  out\gguf\qwen2.5-coder-1.5b-sql-q4_k_m.gguf `
  Q4_K_M 12
```

## Artifacts

| Artifact | Bytes | Size | SHA-256 |
| --- | ---: | ---: | --- |
| `out/qwen2.5-coder-1.5b-sql-merged/model.safetensors` (reference, untouched) | 3,087,466,808 | 2.875 GiB | — |
| `out/gguf/qwen2.5-coder-1.5b-sql-f16.gguf` | 3,093,668,896 | 2.881 GiB | `5D5FA8B72556660E6E0ED9FB44D7C61DC3276D4873573E8128F8AE818EA5D054` |
| `out/gguf/qwen2.5-coder-1.5b-sql-q4_k_m.gguf` | 986,048,032 | 0.918 GiB | `269F929991562009DC43192186B301A59D167F194D543E122AB1A54A7E323F8A` |

Quantizer report: model size `2944.68 MB` -> quant size `934.69 MB`
(21.8 s). The Q4_K_M recipe mixes `q4_K` with `q6_K` for
`token_embd.weight`, `output.weight`, and `ffn_down` tensors — expected for
Q4_K_M, not a custom mix.

## Verification

* Converter: 338 tensors exported, `INFO:hf-to-gguf:Exporting model...` completed
  without warnings about missing tensors.
* `llama-quantize.exe` accepted the fp16 file and produced Q4_K_M.
* `llama-cpp-python 0.3.2` (`.venv-app`) loaded the Q4_K_M file in **0.74 s**
  on CPU (`n_ctx=2048`, `n_threads=12`). llama.cpp warns only that
  `n_ctx_per_seq (2048) < n_ctx_train (32768)`, which is the intended
  deployment context.
* Smoke test with the project `finetuned` prompt, greedy decoding
  (`max_tokens=256`, `temperature=0`), and the project guardrails:
  3/3 valid SQL, 2/3 exact match, 0.73–2.54 s/example.

Full 300-example results and the FP16-vs-Q4_K_M comparison are in
`results/gguf_q4_k_m/` and `results/quantization_benchmark.*`; see
`results/gguf_comparison.md`.

## Re-running

```powershell
cd text2sql
.\.venv-app\Scripts\python.exe eval\evaluate.py `
  --configs fine_tuned_zero_shot --model-kind gguf `
  --gguf-model out\gguf\qwen2.5-coder-1.5b-sql-q4_k_m.gguf `
  --device cpu --max-examples 300 --n-threads 12 `
  --results-dir results\gguf_q4_k_m
```

The separate `--results-dir` is deliberate: it prevents overwriting
`results/fine_tuned_zero_shot.json` from the HF fp16 run.
