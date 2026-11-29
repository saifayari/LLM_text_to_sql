# Convert merged fp16 HF -> GGUF Q4_K_M with llama.cpp

The merged model is **not** committed to git.  GGUF outputs are also ignored
(`*.gguf`).  No external API.  On Windows, use PowerShell; **activate
`.venv-train`** for every Python command (it has `torch`, `transformers`, and
can install `gguf` from `llama.cpp/gguf-py`).  `llama-quantize` itself is a
native llama.cpp binary; no model-serving venv is needed, but keep `.venv-train`
active in the same terminal.

## 0. Prerequisites

```powershell
cd text2sql
.\.venv-train\Scripts\Activate.ps1          # .venv-train

# finish QLoRA + merge first:
python train/finetune_qlora.py --config config/train.yaml --max_steps 200   # smoke test
python train/finetune_qlora.py --config config/train.yaml                  # full run
python train/merge_lora.py --config config/train.yaml                      # CPU merge -> fp16 HF
```

Default merged folder: `out/qwen2.5-coder-1.5b-sql-merged`.

## 1. Build llama.cpp (native tools)

```powershell
# .venv-train is already active in this terminal.
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 4
cd ..
```

Windows binaries after a Release build are under `llama.cpp\build\bin\Release\`.
Older layouts use `llama.cpp\build\bin\`. `llama-quantize.exe` is the quantizer;
`convert_hf_to_gguf.py` is in the llama.cpp root. If `convert_hf_to_gguf.py`
cannot `import gguf`, install the helper into **`.venv-train`**:

```powershell
.\.venv-train\Scripts\Activate.ps1          # .venv-train
python -m pip install -e .\llama.cpp\gguf-py
```

(or set `$env:PYTHONPATH = ".\llama.cpp\gguf-py;$env:PYTHONPATH"`).

## 2. Convert merged fp16 HF -> fp16 GGUF

```powershell
.\.venv-train\Scripts\Activate.ps1          # .venv-train

python .\llama.cpp\convert_hf_to_gguf.py `
    .\out\qwen2.5-coder-1.5b-sql-merged `
    .\out\gguf\qwen2.5-coder-1.5b-sql-f16.gguf `
    --outtype f16
```

Create `.\out\gguf` first if needed. `convert_hf_to_gguf.py` reads
`model.safetensors`, `tokenizer.json`, `config.json`, `tokenizer_config.json`,
and writes a single fp16 GGUF. (`--outtype f16`; do not request bf16.)

## 3. Quantize Q4_K_M

```powershell
.\.venv-train\Scripts\Activate.ps1          # .venv-train (same terminal)

.\llama.cpp\build\bin\Release\llama-quantize.exe `
    .\out\gguf\qwen2.5-coder-1.5b-sql-f16.gguf `
    .\out\gguf\qwen2.5-coder-1.5b-sql-q4_k_m.gguf `
    Q4_K_M
```

If your binary is `llama-quantize.exe` under `build\bin\`, use that path
instead. `Q4_K_M` is exactly the requested quantization. The fp16 GGUF is only
an intermediate; serving uses the Q4_K_M file.

## 4. Serve with llama-cpp-python (app env)

```powershell
.\.venv-app\Scripts\Activate.ps1            # .venv-app for serving, not .venv-train

python -m pip install llama-cpp-python==0.3.2 `
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu `
    --only-binary=llama-cpp-python
```

Then `app_core.inference.load_model(".\out\gguf\qwen2.5-coder-1.5b-sql-q4_k_m.gguf",
n_ctx=2048, n_threads=4, n_gpu_layers=0)`. CPU-only; `n_gpu_layers=0`.
`max_tokens=256`, `temperature=0.0`.

## 5. Fallback on a 4 GB GTX 1650 / slow CPU

* Use `Qwen/Qwen2.5-Coder-0.5B-Instruct` for training smoke tests, then quantize
  the 0.5B merged model; it is much smaller and serves faster on CPU.
* Keep `--max_steps 200` first; run full training on **Kaggle/Colab T4**
  (`bash setup_env.sh train`) if the laptop GPU is too slow. The training script
  is unchanged.
* Q4_K_M halves file size vs fp16; latency on CPU depends on threads. Do not
  claim benchmarks until `eval/benchmark_quant.py` has actually run (Phase 5).
