"""FP16 vs Q4_K_M GGUF benchmark (local llama-cpp-python, no external API).

Metrics: file size, generated tokens/s, mean/median latency, and execution
accuracy on the same fixed test subset.  Both models are loaded in-process on
CPU (`n_gpu_layers=0`, `n_ctx=2048`, `n_threads` configurable, `max_tokens`,
`temperature=0`).  Nothing is invented; if a model file is missing the script
fails.  Writes `results/quantization_benchmark.{csv,json,md}`.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app_core.inference import GenerationConfig, load_model
from app_core.prompts import PromptMode
from eval.evaluate import _read_jsonl, evaluate_example

SEED = 42


def file_size_bytes(path: str | Path) -> int:
    return Path(path).stat().st_size


def tokens_per_second(n_tokens: int, elapsed_seconds: float) -> float | None:
    if elapsed_seconds <= 0:
        return None
    return n_tokens / elapsed_seconds


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if not isinstance(completion, dict):
        return str(completion)
    choices = completion.get("choices") or []
    if not choices:
        return ""
    first = choices[0] or {}
    message = first.get("message") or {}
    content = message.get("content")
    if content is None:
        content = first.get("text")
    return str(content or "")


def _completion_tokens(completion: Any, text: str) -> int:
    if isinstance(completion, dict):
        usage = completion.get("usage") or {}
        value = usage.get("completion_tokens")
        if isinstance(value, int):
            return value
        timings = completion.get("timings") or {}
        value = timings.get("predicted_n")
        if isinstance(value, int):
            return value
    # llama.cpp doesn't always populate usage; approximate only for throughput,
    # execution accuracy does not use this count. Mark approximate separately.
    return max(1, len(text.split()))


def _benchmark_generation(
    model: Any, messages: list[dict[str, str]], max_tokens: int
) -> tuple[str, float, int, dict[str, Any]]:
    started = time.perf_counter()
    completion = model.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        repeat_penalty=1.05,
        seed=SEED,
    )
    elapsed = time.perf_counter() - started
    text = _completion_text(completion)
    n_tokens = _completion_tokens(completion, text)
    return text, elapsed, n_tokens, completion if isinstance(completion, dict) else {}


def _execution_accuracy(
    *,
    model: Any,
    records: Sequence[dict[str, Any]],
    mode: PromptMode,
    max_tokens: int,
    timeout_seconds: float,
    row_cap: int,
    rows_per_table: int,
    seed: int,
) -> dict[str, Any]:
    # Reuse the Phase 3 scorer; local model only.
    metrics = []
    for record in records:
        metrics.append(
            evaluate_example(
                record=record,
                model=model,
                mode=mode,
                generation=GenerationConfig(max_tokens=max_tokens, temperature=0.0, seed=seed),
                agent=False,
                max_retries=0,
                timeout_seconds=timeout_seconds,
                row_cap=row_cap,
                rows_per_table=rows_per_table,
                seed=seed,
            )
        )
    correct = sum(1 for m in metrics if m.execution_accuracy)
    n = len(metrics)
    return {
        "n": n,
        "execution_accuracy": (correct / n) if n else None,
        "exact_match": (sum(1 for m in metrics if m.exact_match) / n) if n else None,
        "valid_sql_rate": (sum(1 for m in metrics if m.valid_sql) / n) if n else None,
        "hallucinated_identifier_rate": (sum(1 for m in metrics if m.hallucinated_identifiers) / n)
        if n
        else None,
    }


def _latency_throughput(
    *,
    model: Any,
    records: Sequence[dict[str, Any]],
    max_tokens: int,
) -> dict[str, Any]:
    latencies: list[float] = []
    total_tokens = 0
    total_time = 0.0
    approximate_tokens = True

    for record in records:
        schema = str(record.get("context") or record.get("schema") or "")
        question = str(record.get("question") or "")
        from app_core.prompts import build_messages

        messages = build_messages(schema, question, mode="finetuned")
        _text, elapsed, n_tokens, completion = _benchmark_generation(model, messages, max_tokens)
        latencies.append(elapsed * 1000)
        total_tokens += n_tokens
        total_time += elapsed
        if isinstance(completion, dict):
            usage = completion.get("usage") or {}
            timings = completion.get("timings") or {}
            if isinstance(usage.get("completion_tokens"), int) or isinstance(
                timings.get("predicted_n"), int
            ):
                approximate_tokens = False

    return {
        "mean_latency_ms": statistics.mean(latencies) if latencies else None,
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "total_latency_ms": sum(latencies),
        "generated_tokens": total_tokens,
        "elapsed_seconds": total_time,
        "tokens_per_second": tokens_per_second(total_tokens, total_time),
        "token_count_approximate": approximate_tokens,
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "TODO"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. `.venv-app`; local GGUF only; CPU."""
    parser = argparse.ArgumentParser(description="FP16 vs Q4_K_M GGUF benchmark.")
    parser.add_argument(
        "--fp16-model", required=True, help="fp16 GGUF (convert_hf_to_gguf --outtype f16)."
    )
    parser.add_argument("--q4-model", required=True, help="Q4_K_M GGUF (llama-quantize Q4_K_M).")
    parser.add_argument("--test-file", default=str(ROOT / "data" / "processed" / "test.jsonl"))
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--max-examples", type=int, default=50)
    parser.add_argument(
        "--mode", default="finetuned", choices=["zero_shot", "few_shot", "cot", "finetuned"]
    )
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-threads", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout-seconds", type=float, default=2.0)
    parser.add_argument("--row-cap", type=int, default=100)
    parser.add_argument("--rows-per-table", type=int, default=6)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skip-accuracy", action="store_true")
    args = parser.parse_args(argv)

    test_path = Path(args.test_file)
    if not test_path.is_absolute():
        test_path = ROOT / test_path
    if not test_path.exists():
        raise FileNotFoundError(f"test set not found: {test_path}")
    records = _read_jsonl(test_path)[: args.max_examples]

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []

    for label, model_path in (("FP16", args.fp16_model), ("Q4_K_M", args.q4_model)):
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"{label} GGUF not found: {path}")
        model = load_model(
            path, n_ctx=args.n_ctx, n_threads=args.n_threads, n_gpu_layers=0, verbose=False
        )

        speed = _latency_throughput(model=model, records=records, max_tokens=args.max_tokens)
        accuracy = {"n": len(records)}
        if not args.skip_accuracy:
            accuracy = _execution_accuracy(
                model=model,
                records=records,
                mode=args.mode,  # type: ignore[arg-type]
                max_tokens=args.max_tokens,
                timeout_seconds=args.timeout_seconds,
                row_cap=args.row_cap,
                rows_per_table=args.rows_per_table,
                seed=args.seed,
            )

        rows.append(
            {
                "quantization": label,
                "model_path": str(path),
                "size_bytes": file_size_bytes(path),
                "size_mb": file_size_bytes(path) / (1024 * 1024),
                "n_ctx": args.n_ctx,
                "n_threads": args.n_threads,
                "max_tokens": args.max_tokens,
                "n_gpu_layers": 0,
                **speed,
                **accuracy,
            }
        )
        print(
            f"[quant] {label}: size_mb={rows[-1]['size_mb']:.1f} tokens/s={_fmt(rows[-1]['tokens_per_second'])} exec={_fmt(rows[-1].get('execution_accuracy'))}"
        )

    fp16 = next(r for r in rows if r["quantization"] == "FP16")
    q4 = next(r for r in rows if r["quantization"] == "Q4_K_M")
    payload = {
        "rows": rows,
        "size_ratio_q4_vs_fp16": (q4["size_bytes"] / fp16["size_bytes"])
        if fp16["size_bytes"]
        else None,
        "note": "No number is reported unless both GGUFs were actually run.",
    }

    json_path = results_dir / "quantization_benchmark.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    csv_path = results_dir / "quantization_benchmark.csv"
    fieldnames = [
        "quantization",
        "model_path",
        "size_bytes",
        "size_mb",
        "mean_latency_ms",
        "median_latency_ms",
        "tokens_per_second",
        "generated_tokens",
        "elapsed_seconds",
        "token_count_approximate",
        "n",
        "execution_accuracy",
        "exact_match",
        "valid_sql_rate",
        "hallucinated_identifier_rate",
        "n_ctx",
        "n_threads",
        "max_tokens",
        "n_gpu_layers",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    md = (
        "| Quantization | Size (MB) | tokens/s | Mean latency ms | Exec acc | N |\n"
        "|---|---|---|---|---|---|\n"
        + "\n".join(
            f"| {r['quantization']} | {_fmt(r['size_mb'])} | {_fmt(r['tokens_per_second'])} | "
            f"{_fmt(r['mean_latency_ms'])} | {_fmt(r.get('execution_accuracy'))} | {r['n']} |"
            for r in rows
        )
        + "\n"
    )
    (results_dir / "quantization_benchmark.md").write_text(md, encoding="utf-8")
    print(f"[quant] wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
