"""Evaluation for Text2SQL Assistant.

Phase 3 baseline uses the **local pretrained** base model (no fine-tuning, no
external API) with `zero_shot`, `few_shot` and `cot` on the same fixed 300
example test set.  The same script supports the Phase 5 configurations:

* ``base_zero_shot`` / ``A``
* ``base_few_shot`` / ``B``
* ``base_cot`` / ``C``
* ``fine_tuned_zero_shot`` / ``D``
* ``fine_tuned_agent`` / ``E``
* ``fine_tuned_0_5b`` / ``F``

Metrics: execution accuracy, exact match (sqlglot-normalized), valid-SQL rate,
hallucinated-identifier rate, latency, retries, error rate.

Writes ``results/summary.csv``, ``results/<config>.json``,
``results/<config>_predictions.jsonl`` and ``results/eval_summary.md``.
No result is invented; missing tests/models fail explicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

# Make repo root importable when run as ``python eval/evaluate.py``.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sqlglot
from sqlglot import exp

from app_core.agent import run_with_retry
from app_core.guardrails import (
    SQLiteExecutionError,
    SQLiteTimeoutError,
    UnsafeSQLError,
    check_sql,
    execute_readonly,
)
from app_core.inference import GenerationConfig, generate_sql, load_model
from app_core.prompts import UNANSWERABLE, PromptMode
from data.fake_db import normalize_sqlite_sql

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SMOKE_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
SEED = 42

SUMMARY_COLUMNS = [
    "config",
    "model",
    "mode",
    "agent",
    "model_kind",
    "n",
    "gold_executable",
    "execution_accuracy",
    "execution_accuracy_on_gold_executable",
    "exact_match",
    "valid_sql_rate",
    "hallucinated_identifier_rate",
    "unanswerable_rate",
    "mean_latency_ms",
    "median_latency_ms",
    "retries_mean",
    "error_rate",
]


@dataclass
class EvalConfig:
    """One evaluation configuration."""

    name: str
    mode: PromptMode
    agent: bool = False
    model_kind: str = "hf"
    model_name: str = BASE_MODEL


@dataclass
class ExampleMetrics:
    """Per-example record."""

    id: str
    question: str
    schema: str
    gold_sql: str
    predicted_sql: str
    raw_prediction: str
    execution_accuracy: bool
    exact_match: bool
    valid_sql: bool
    safe_sql: bool
    execution_success: bool
    gold_executable: bool
    hallucinated_identifiers: list[str]
    unanswerable: bool
    latency_ms: float
    attempts: int
    retries: int
    history: list[dict[str, Any]]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return asdict(self)


CONFIGS: dict[str, EvalConfig] = {
    "base_zero_shot": EvalConfig("base_zero_shot", "zero_shot", model_name=BASE_MODEL),
    "base_few_shot": EvalConfig("base_few_shot", "few_shot", model_name=BASE_MODEL),
    "base_cot": EvalConfig("base_cot", "cot", model_name=BASE_MODEL),
    "fine_tuned_zero_shot": EvalConfig(
        "fine_tuned_zero_shot",
        "finetuned",
        model_kind="auto",
        model_name=BASE_MODEL,
    ),
    "fine_tuned_agent": EvalConfig(
        "fine_tuned_agent",
        "finetuned",
        agent=True,
        model_kind="auto",
        model_name=BASE_MODEL,
    ),
    "fine_tuned_0_5b": EvalConfig(
        "fine_tuned_0_5b",
        "finetuned",
        model_kind="auto",
        model_name=SMOKE_MODEL,
    ),
}

ALIASES = {
    "A": "base_zero_shot",
    "B": "base_few_shot",
    "C": "base_cot",
    "D": "fine_tuned_zero_shot",
    "E": "fine_tuned_agent",
    "F": "fine_tuned_0_5b",
}

BASELINE_CONFIGS = ["base_zero_shot", "base_few_shot", "base_cot"]
ALL_CONFIGS = list(CONFIGS)


class HFChatModel:
    """Minimal local Hugging Face chat model adapter.

    Provides ``create_chat_completion`` compatible with
    :func:`app_core.inference.generate_sql`.  No API, no remote execution.
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        device: str = "auto",
        dtype: str = "auto",
        max_input_tokens: int = 2048,
        trust_remote_code: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_name_or_path = model_name_or_path
        self.max_input_tokens = max_input_tokens

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if dtype == "auto":
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        elif dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "float32":
            torch_dtype = torch.float32
        else:
            raise ValueError("dtype must be auto/float16/float32; bf16 is not supported on GTX 1650")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        ).to(self.device)
        self.model.eval()

    def create_chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 40,
        repeat_penalty: float = 1.05,
        seed: int = SEED,
        **_: Any,
    ) -> dict[str, Any]:
        """Generate one assistant message locally."""
        torch = self._torch

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        tokenizer_max = getattr(self.tokenizer, "model_max_length", self.max_input_tokens)
        if tokenizer_max is None or tokenizer_max > 10_000_000:
            tokenizer_max = self.max_input_tokens
        max_input_tokens = min(self.max_input_tokens, int(tokenizer_max))
        # Leave room for generated tokens.
        max_input_tokens = max(8, min(max_input_tokens, self.max_input_tokens))

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        input_len = int(inputs["input_ids"].shape[1])

        torch.manual_seed(seed)
        do_sample = temperature > 0.0
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": repeat_penalty,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generate_kwargs["temperature"] = temperature

        with torch.no_grad():
            output = self.model.generate(**inputs, **generate_kwargs)

        generated_ids = output[0][input_len:]
        content = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return {"choices": [{"message": {"content": content}}]}


def _value_key(value: Any) -> tuple[str, Any]:
    """Canonical key for SQLite values."""
    if value is None:
        return ("null", None)
    if isinstance(value, bool):
        return ("num", 1.0 if value else 0.0)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return ("num", "nan")
        return ("num", float(value))
    return ("text", str(value))


def _row_key(row: Sequence[Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(_value_key(value) for value in row)


def result_set_equal(
    predicted_rows: Sequence[Sequence[Any]],
    gold_rows: Sequence[Sequence[Any]],
    ordered: bool,
) -> bool:
    """Compare result sets; order-insensitive unless ``ORDER BY`` is in gold."""
    if len(predicted_rows) != len(gold_rows):
        return False
    predicted_keys = [_row_key(row) for row in predicted_rows]
    gold_keys = [_row_key(row) for row in gold_rows]
    if ordered:
        return predicted_keys == gold_keys
    return sorted(predicted_keys) == sorted(gold_keys)


def has_order_by(sql: str) -> bool:
    """Return True if the top-level SQL contains ORDER BY."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return False
    if tree is None:
        return False
    return tree.find(exp.Ordered) is not None


def normalize_sql(sql: str) -> str:
    """Canonicalize SQLite SQL with sqlglot for exact match."""
    if not sql or not sql.strip():
        return ""
    if sql.strip().upper() == UNANSWERABLE:
        return UNANSWERABLE
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return sql.strip().lower().rstrip(";").strip()
    if tree is None:
        return ""
    for identifier in tree.find_all(exp.Identifier):
        if not identifier.quoted:
            identifier.set("this", identifier.name.lower())
    return tree.sql(dialect="sqlite").strip().lower().rstrip(";").strip()


def exact_match(predicted_sql: str, gold_sql: str) -> bool:
    """Exact match after sqlglot normalization."""
    if predicted_sql.strip().upper() == UNANSWERABLE:
        return gold_sql.strip().upper() == UNANSWERABLE
    return normalize_sql(predicted_sql) == normalize_sql(gold_sql)


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _mean(values: Sequence[float]) -> float | None:
    return statistics.mean(values) if values else None


def _median(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_test(path: Path, max_examples: int | None, seed: int) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"test set not found: {path}. Activate .venv-train and run "
            "`python data/prepare_data.py --config config/train.yaml`."
        )
    records = _read_jsonl(path)
    records.sort(key=lambda item: str(item.get("id") or item.get("source_index") or ""))
    if max_examples is not None and max_examples < len(records):
        # Deterministic subset; never re-use training data.
        import random

        rng = random.Random(seed)
        records = sorted(records, key=lambda _: rng.random())[:max_examples]
    return records


def _model_kind(config: EvalConfig, args: argparse.Namespace) -> str:
    requested = args.model_kind
    if requested != "auto":
        return requested
    if config.model_kind != "auto":
        return config.model_kind
    if args.gguf_model and config.agent:
        return "gguf"
    return "hf"


def _model_name(config: EvalConfig, args: argparse.Namespace) -> str:
    if args.model:
        return args.model
    if config.name in {"fine_tuned_zero_shot", "fine_tuned_agent"}:
        return args.fine_tuned_model or config.model_name
    if config.name == "fine_tuned_0_5b":
        return args.fine_tuned_model or SMOKE_MODEL
    return config.model_name


def _load_model(
    *,
    kind: str,
    model_name: str,
    args: argparse.Namespace,
    cache: dict[tuple[str, str], Any],
) -> Any:
    key = (kind, model_name)
    if key in cache:
        return cache[key]

    if kind == "gguf":
        model_path = args.gguf_model or model_name
        model = load_model(
            model_path,
            n_ctx=args.n_ctx,
            n_threads=args.n_threads,
            n_gpu_layers=0,
            verbose=False,
        )
    else:
        model = HFChatModel(
            model_name,
            device=args.device,
            dtype=args.dtype,
            max_input_tokens=args.n_ctx,
        )

    cache[key] = model
    return model


def _generate(
    model: Any,
    schema: str,
    question: str,
    mode: PromptMode,
    generation: GenerationConfig,
    feedback: str | None = None,
) -> str:
    return generate_sql(
        schema,
        question,
        mode,
        model=model,
        config=generation,
        feedback=feedback,
    )


def _execute_readonly(sql: str, schema: str, **kwargs: Any) -> Any:
    return execute_readonly(sql, schema, **kwargs)


def evaluate_example(
    *,
    record: dict[str, Any],
    model: Any,
    mode: PromptMode,
    generation: GenerationConfig,
    agent: bool,
    max_retries: int,
    timeout_seconds: float,
    row_cap: int,
    rows_per_table: int,
    seed: int,
) -> ExampleMetrics:
    """Run one example; no exception escapes, metrics stay honest."""
    schema = str(record.get("context") or record.get("schema") or "").strip()
    question = str(record.get("question") or "").strip()
    gold_sql = str(record.get("answer") or record.get("gold_sql") or "").strip()
    example_id = str(record.get("id") or record.get("source_index") or "")
    gold_ordered = has_order_by(gold_sql)

    started = time.perf_counter()
    error: str | None = None
    raw_prediction = ""
    predicted_sql = ""
    history: list[dict[str, Any]] = []
    attempts = 0

    try:
        if agent:
            def generate_fn(
                s: str,
                q: str,
                m: PromptMode,
                feedback: str | None = None,
            ) -> str:
                return _generate(model, s, q, m, generation, feedback=feedback)

            def execute_fn(sql: str, s: str, **kwargs: Any) -> Any:
                return execute_readonly(
                    sql,
                    s,
                    hint_sql=gold_sql,
                    **kwargs,
                )

            retry = run_with_retry(
                schema,
                question,
                mode,
                generate_fn=generate_fn,
                execute_fn=execute_fn,
                max_retries=max_retries,
                timeout_seconds=timeout_seconds,
                row_cap=row_cap,
                rows_per_table=rows_per_table,
                seed=seed,
            )
            predicted_sql = retry.sql
            raw_prediction = predicted_sql
            attempts = retry.attempts
            history = [item.to_dict() for item in retry.history]
            pred_execution = retry.result
        else:
            raw_prediction = _generate(model, schema, question, mode, generation)
            predicted_sql = raw_prediction
            pred_execution = None
            attempts = 1
    except Exception as exc:  # generation/model failure; recorded, not hidden
        error = f"generation error: {exc}"
        latency_ms = (time.perf_counter() - started) * 1000
        return ExampleMetrics(
            id=example_id,
            question=question,
            schema=schema,
            gold_sql=gold_sql,
            predicted_sql="",
            raw_prediction="",
            execution_accuracy=False,
            exact_match=False,
            valid_sql=False,
            safe_sql=False,
            execution_success=False,
            gold_executable=False,
            hallucinated_identifiers=[],
            unanswerable=False,
            latency_ms=latency_ms,
            attempts=attempts or 1,
            retries=max(0, (attempts or 1) - 1),
            history=history,
            error=error,
        )

    # Guardrails on final prediction.
    if predicted_sql.strip().upper() == UNANSWERABLE:
        verdict_ok = False
        hallucinated: list[str] = []
        safe_sql = False
        unanswerable = True
    else:
        verdict = check_sql(predicted_sql, schema)
        verdict_ok = verdict.ok
        hallucinated = list(verdict.hallucinated_identifiers)
        safe_sql = verdict.ok
        unanswerable = False

    # Execute predicted on the same synthetic sandbox as gold.
    pred_rows: list[list[Any]] | None = None
    pred_columns: list[str] = []
    execution_success = False

    if safe_sql:
        if agent and pred_execution is not None:
            execution_success = True
            pred_rows = pred_execution.rows
            pred_columns = pred_execution.columns
        else:
            try:
                execution = execute_readonly(
                    predicted_sql,
                    schema,
                    timeout_seconds=timeout_seconds,
                    row_cap=row_cap,
                    rows_per_table=rows_per_table,
                    seed=seed,
                    hint_sql=gold_sql,
                )
                execution_success = True
                pred_rows = execution.rows
                pred_columns = execution.columns
            except (UnsafeSQLError, SQLiteExecutionError, SQLiteTimeoutError) as exc:
                error = f"execution error: {exc}"
            except Exception as exc:
                error = f"execution error: {exc}"

    # Gold on a separate synthetic sandbox.
    gold_rows: list[list[Any]] | None = None
    gold_columns: list[str] = []
    gold_executable = False
    try:
        gold_execution = execute_readonly(
            gold_sql,
            schema,
            timeout_seconds=timeout_seconds,
            row_cap=row_cap,
            rows_per_table=rows_per_table,
            seed=seed,
            hint_sql=gold_sql,
        )
        gold_executable = True
        gold_rows = gold_execution.rows
        gold_columns = gold_execution.columns
    except Exception as exc:
        # Dataset inconsistencies are counted, not hidden. See `gold_executable`.
        gold_error = f"gold execution error: {exc}"
        error = gold_error if error is None else f"{error}; {gold_error}"

    exec_correct = bool(
        execution_success
        and gold_executable
        and pred_rows is not None
        and gold_rows is not None
        and result_set_equal(pred_rows, gold_rows, ordered=gold_ordered)
    )
    em = exact_match(predicted_sql, gold_sql)
    valid_sql = safe_sql and execution_success

    latency_ms = (time.perf_counter() - started) * 1000

    return ExampleMetrics(
        id=example_id,
        question=question,
        schema=schema,
        gold_sql=gold_sql,
        predicted_sql=predicted_sql,
        raw_prediction=raw_prediction,
        execution_accuracy=exec_correct,
        exact_match=em,
        valid_sql=valid_sql,
        safe_sql=safe_sql,
        execution_success=execution_success,
        gold_executable=gold_executable,
        hallucinated_identifiers=hallucinated,
        unanswerable=unanswerable,
        latency_ms=latency_ms,
        attempts=attempts or 1,
        retries=max(0, (attempts or 1) - 1),
        history=history,
        error=error,
    )


def summarize(config: EvalConfig, metrics: Sequence[ExampleMetrics], model_name: str) -> dict[str, Any]:
    """Aggregate per-example metrics; ``None`` when denominator is zero."""
    n = len(metrics)
    correct = sum(1 for item in metrics if item.execution_accuracy)
    gold_executable = sum(1 for item in metrics if item.gold_executable)
    exact = sum(1 for item in metrics if item.exact_match)
    valid = sum(1 for item in metrics if item.valid_sql)
    hallucinated = sum(1 for item in metrics if item.hallucinated_identifiers)
    unanswerable = sum(1 for item in metrics if item.unanswerable)
    errors = sum(1 for item in metrics if item.error)
    latencies = [item.latency_ms for item in metrics]
    retries = [float(item.retries) for item in metrics]

    return {
        "config": config.name,
        "model": model_name,
        "mode": config.mode,
        "agent": config.agent,
        "model_kind": config.model_kind,
        "n": n,
        "gold_executable": gold_executable,
        "execution_accuracy": _rate(correct, n),
        "execution_accuracy_on_gold_executable": _rate(correct, gold_executable),
        "exact_match": _rate(exact, n),
        "valid_sql_rate": _rate(valid, n),
        "hallucinated_identifier_rate": _rate(hallucinated, n),
        "unanswerable_rate": _rate(unanswerable, n),
        "mean_latency_ms": _mean(latencies),
        "median_latency_ms": _median(latencies),
        "retries_mean": _mean(retries),
        "error_rate": _rate(errors, n),
    }


def _markdown_table(summaries: Sequence[dict[str, Any]]) -> str:
    headers = [
        "Config",
        "Exec acc",
        "Exec acc (gold exec)",
        "Exact match",
        "Valid SQL",
        "Hallucinated",
        "N",
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in summaries:
        def fmt(key: str) -> str:
            value = row.get(key)
            if value is None:
                return "TODO"
            if isinstance(value, float):
                return f"{value:.3f}"
            return str(value)

        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["config"]),
                    fmt("execution_accuracy"),
                    fmt("execution_accuracy_on_gold_executable"),
                    fmt("exact_match"),
                    fmt("valid_sql_rate"),
                    fmt("hallucinated_identifier_rate"),
                    str(row["n"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def run_config(
    *,
    config: EvalConfig,
    args: argparse.Namespace,
    test_records: Sequence[dict[str, Any]],
    generation: GenerationConfig,
    cache: dict[tuple[str, str], Any],
) -> tuple[dict[str, Any], list[ExampleMetrics]]:
    """Run one configuration on the test set."""
    kind = _model_kind(config, args)
    model_name = _model_name(config, args)
    if kind == "gguf":
        model_name = args.gguf_model or model_name
    model = _load_model(kind=kind, model_name=model_name, args=args, cache=cache)

    metrics: list[ExampleMetrics] = []
    for record in test_records:
        metrics.append(
            evaluate_example(
                record=record,
                model=model,
                mode=config.mode,
                generation=generation,
                agent=config.agent,
                max_retries=args.max_retries,
                timeout_seconds=args.timeout_seconds,
                row_cap=args.row_cap,
                rows_per_table=args.rows_per_table,
                seed=args.seed,
            )
        )

    summary = summarize(config, metrics, model_name)
    return summary, metrics


def _resolve_config(name: str) -> EvalConfig:
    key = name.strip()
    key = ALIASES.get(key.upper(), key)
    if key not in CONFIGS:
        raise ValueError(f"unknown config {name!r}; choices: {sorted(CONFIGS)} + {sorted(ALIASES)}")
    return CONFIGS[key]


def _write_charts(summaries: Sequence[dict[str, Any]], results_dir: Path) -> Path:
    """Write matplotlib bar charts for key metrics; no invented values."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts_dir = results_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("execution_accuracy", "Execution accuracy"),
        ("exact_match", "Exact match"),
        ("valid_sql_rate", "Valid SQL rate"),
        ("hallucinated_identifier_rate", "Hallucinated identifier rate"),
    ]
    labels = [str(row["config"]) for row in summaries]

    for key, title in metrics:
        values = [row.get(key) if row.get(key) is not None else float("nan") for row in summaries]
        fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(labels)), 4))
        ax.bar(labels, values, color="steelblue")
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("rate")
        ax.tick_params(axis="x", rotation=30)
        for label in ax.get_xticklabels():
            label.set_ha("right")
        fig.tight_layout()
        fig.savefig(charts_dir / f"{key}.png", dpi=150)
        plt.close(fig)

    # combined
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(labels)), 4))
    width = 0.18
    x = list(range(len(labels)))
    for idx, (key, title) in enumerate(metrics):
        vals = [row.get(key) if row.get(key) is not None else 0 for row in summaries]
        ax.bar([i + idx * width for i in x], vals, width=width, label=title)
    ax.set_xticks([i + width * (len(metrics) - 1) / 2 for i in x])
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("Text2SQL evaluation")
    fig.tight_layout()
    fig.savefig(charts_dir / "summary.png", dpi=150)
    plt.close(fig)

    return charts_dir


def _write_summary(results_dir: Path, summaries: Sequence[dict[str, Any]]) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "summary.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for summary in summaries:
            writer.writerow({key: summary.get(key) for key in SUMMARY_COLUMNS})
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Text2SQL evaluation (local models only).")
    parser.add_argument("--config", default=str(ROOT / "config" / "train.yaml"), help="YAML config (paths)")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=ALL_CONFIGS,
        help="Configs. Phase 3 baseline passes base_zero_shot base_few_shot base_cot. Aliases A-F.",
    )
    parser.add_argument("--model-kind", choices=["auto", "hf", "gguf"], default="auto")
    parser.add_argument("--model", default=None, help="Local HF model id/path or GGUF path")
    parser.add_argument("--fine-tuned-model", default=None, help="Merged fine-tuned HF dir or GGUF")
    parser.add_argument("--gguf-model", default=None, help="Local GGUF for GGUF mode / agent")
    parser.add_argument("--base-model", default=BASE_MODEL, help="Base model id (informational)")
    parser.add_argument("--test-file", default=str(ROOT / "data" / "processed" / "test.jsonl"))
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--max-examples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--timeout-seconds", type=float, default=2.0)
    parser.add_argument("--row-cap", type=int, default=100)
    parser.add_argument("--rows-per-table", type=int, default=6)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-threads", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32"])
    args = parser.parse_args(argv)

    # Load YAML only for paths/defaults when present; CLI wins.
    try:
        import yaml

        config_path = Path(args.config)
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as handle:
                yaml_config = yaml.safe_load(handle) or {}
            if args.test_file == str(ROOT / "data" / "processed" / "test.jsonl"):
                test_cfg = (yaml_config.get("eval") or {}).get("test_file")
                if test_cfg:
                    args.test_file = str(ROOT / test_cfg) if not Path(test_cfg).is_absolute() else test_cfg
            if args.gguf_model is None:
                args.gguf_model = (yaml_config.get("eval") or {}).get("gguf_model")
    except Exception:
        # YAML is optional for evaluation; CLI remains authoritative.
        pass

    test_path = Path(args.test_file)
    if not test_path.is_absolute():
        test_path = ROOT / test_path
    test_records = _load_test(test_path, max_examples=args.max_examples, seed=args.seed)

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    generation = GenerationConfig(
        max_tokens=args.max_new_tokens,
        temperature=0.0,
        n_ctx=args.n_ctx,
        n_threads=args.n_threads,
        n_gpu_layers=0,
        seed=args.seed,
    )

    cache: dict[tuple[str, str], Any] = {}
    summaries: list[dict[str, Any]] = []

    for config_name in args.configs:
        config = _resolve_config(config_name)
        summary, metrics = run_config(
            config=config,
            args=args,
            test_records=test_records,
            generation=generation,
            cache=cache,
        )

        config_path = results_dir / f"{config.name}.json"
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {"summary": summary, "per_example": [m.to_dict() for m in metrics]},
                handle,
                indent=2,
                ensure_ascii=False,
            )
            handle.write("\n")

        _write_jsonl(results_dir / f"{config.name}_predictions.jsonl", [m.to_dict() for m in metrics])
        summaries.append(summary)
        print(f"[eval] {config.name}: {json.dumps(summary, ensure_ascii=False)}")

    summary_path = _write_summary(results_dir, summaries)
    markdown_path = results_dir / "eval_summary.md"
    markdown_path.write_text(_markdown_table(summaries) + "\n", encoding="utf-8")
    charts_dir = _write_charts(summaries, results_dir)

    print(f"[eval] wrote {summary_path}")
    print(f"[eval] wrote {markdown_path}")
    print(f"[eval] wrote charts to {charts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
