"""QLoRA 4-bit fine-tuning for Text2SQL Assistant.

Hardware target: Windows + GTX 1650 4 GB (Turing, fp16, **no bf16**), but the
script is unchanged on Kaggle/Colab T4.  No external API.  Uses Hugging Face
``transformers`` + ``peft`` + ``trl`` (+ ``bitsandbytes``) with:

* 4-bit nf4 QLoRA, fp16 compute, no bf16;
* batch size 1, gradient accumulation 16, gradient checkpointing;
* max_length 384, paged_adamw_8bit, Trainer amp off (not needed; the 4-bit
  layers already compute in fp16 -- see training.fp16 in the config);
* ``save_steps`` + ``save_total_limit=2``;
* resumable from checkpoints (``--resume`` / ``--resume_from_checkpoint``);
* ``--max_steps`` for a 200-step smoke test;
* one shared system prompt (``app_core.prompts.SYSTEM_PROMPT``).

All settings come from ``config/train.yaml``; CLI flags override.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Make repo root importable when run as ``python train/finetune_qlora.py``.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app_core.prompts import messages_to_chatml, training_messages

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SMOKE_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
SEED = 42


def _load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    config_path = Path(path)
    if not config_path.is_absolute() and not config_path.exists():
        config_path = ROOT / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config {config_path} must contain a mapping")
    return data


def _cfg(config: dict[str, Any], dotted: str, default: Any = None) -> Any:
    current: Any = config
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _render_messages(tokenizer: Any, messages: Sequence[dict[str, str]]) -> str:
    """Render ChatML; use tokenizer's chat template when available."""
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            pass
    return messages_to_chatml(list(messages))


def _prepare_record(record: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    """Ensure a `text` field matching inference ChatML."""
    if record.get("text"):
        text = record["text"]
    elif record.get("messages"):
        text = _render_messages(tokenizer, record["messages"])
    elif record.get("context") and record.get("question") and record.get("answer"):
        text = _render_messages(
            tokenizer,
            training_messages(record["context"], record["question"], record["answer"]),
        )
    else:
        raise ValueError(f"record is missing text/messages: {record}")

    return {"text": text}


def _load_json_dataset(path: Path, tokenizer: Any) -> Any:
    from datasets import Dataset

    if not path.exists():
        raise FileNotFoundError(
            f"dataset file not found: {path}. Activate .venv-train and run "
            "`python data/prepare_data.py --config config/train.yaml`."
        )
    records = _read_jsonl(path)
    if not records:
        raise ValueError(f"dataset file is empty: {path}")
    return Dataset.from_list([_prepare_record(record, tokenizer) for record in records])


def _quantization_config(config: dict[str, Any]) -> Any:
    import torch
    from transformers import BitsAndBytesConfig

    quant = _cfg(config, "quantization", {}) or {}
    compute_dtype_name = str(quant.get("bnb_4bit_compute_dtype", "float16"))
    if compute_dtype_name in {"bfloat16", "bf16"}:
        raise ValueError("bf16 is not supported on GTX 1650; use float16")
    compute_dtype = torch.float16

    return BitsAndBytesConfig(
        load_in_4bit=bool(quant.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(quant.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=bool(quant.get("bnb_4bit_use_double_quant", True)),
    )


def _peft_config(config: dict[str, Any]) -> Any:
    from peft import LoraConfig

    lora = _cfg(config, "lora", {}) or {}
    target_modules = lora.get("target_modules") or [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    return LoraConfig(
        r=int(lora.get("r", 16)),
        lora_alpha=int(lora.get("alpha", 32)),
        lora_dropout=float(lora.get("dropout", 0.05)),
        bias=str(lora.get("bias", "none")),
        task_type=str(lora.get("task_type", "CAUSAL_LM")),
        target_modules=list(target_modules),
    )


def _resolved_seed(args: argparse.Namespace, config: dict[str, Any]) -> int:
    """Seed precedence: CLI > training.seed > seed."""
    if getattr(args, "seed", None) is not None:
        return int(args.seed)
    return int(_cfg(config, "training.seed", _cfg(config, "seed", SEED)))


def _training_arguments(config: dict[str, Any], output_dir: Path, args: argparse.Namespace) -> Any:
    import torch
    from transformers import TrainingArguments

    try:
        from trl import SFTConfig

        args_class = SFTConfig
    except ImportError:
        args_class = TrainingArguments

    train = _cfg(config, "training", {}) or {}

    def value(cli_name: str, key: str, default: Any) -> Any:
        cli_value = getattr(args, cli_name, None)
        if cli_value is not None:
            return cli_value
        return train.get(key, default)

    num_train_epochs = value("num_train_epochs", "num_train_epochs", 2)
    max_steps = int(value("max_steps", "max_steps", -1))
    save_steps = int(value("save_steps", "save_steps", 100))
    eval_steps = int(value("eval_steps", "eval_steps", save_steps))
    report_to = train.get("report_to", "none")
    if report_to in {"none", None, ""}:
        report_to = "none"

    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(num_train_epochs),
        "max_steps": max_steps,
        "per_device_train_batch_size": int(
            value("per_device_train_batch_size", "per_device_train_batch_size", 1)
        ),
        "per_device_eval_batch_size": int(train.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(
            value("gradient_accumulation_steps", "gradient_accumulation_steps", 16)
        ),
        "gradient_checkpointing": bool(
            value("gradient_checkpointing", "gradient_checkpointing", True)
        ),
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": float(value("learning_rate", "learning_rate", 0.0002)),
        "lr_scheduler_type": str(train.get("lr_scheduler_type", "cosine")),
        "warmup_ratio": float(train.get("warmup_ratio", 0.03)),
        "weight_decay": float(train.get("weight_decay", 0.0)),
        "optim": str(train.get("optim", "paged_adamw_8bit")),
        "fp16": bool(train.get("fp16", False)),
        "bf16": bool(train.get("bf16", False)),
        "logging_steps": int(train.get("logging_steps", 10)),
        "save_steps": save_steps,
        "save_total_limit": int(value("save_total_limit", "save_total_limit", 2)),
        "save_strategy": str(train.get("save_strategy", "steps")),
        "eval_strategy": str(train.get("eval_strategy", "steps")),
        "eval_steps": eval_steps,
        "load_best_model_at_end": bool(train.get("load_best_model_at_end", False)),
        "report_to": report_to,
        "seed": int(_resolved_seed(args, config)),
        "data_seed": int(_resolved_seed(args, config)),
        "dataloader_num_workers": int(train.get("dataloader_num_workers", 0)),
        "group_by_length": bool(train.get("group_by_length", True)),
        "save_safetensors": True,
        "remove_unused_columns": True,
        "use_cpu": False,
    }

    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA training requires a CUDA GPU with bitsandbytes. "
            "No bf16; use fp16. Fallbacks: run the same script on Kaggle/Colab T4, "
            "or do a pipeline smoke test with Qwen/Qwen2.5-Coder-0.5B-Instruct. "
            "CPU-only torch can run data prep and pytest, not QLoRA."
        )
    if bool(train.get("bf16", False)):
        raise ValueError(
            "bf16 is not supported on the GTX 1650 (compute capability 7.5). "
            "Keep bf16: false and let the 4-bit layers compute in fp16."
        )

    supported = set(inspect.signature(args_class).parameters)
    return args_class(**{key: val for key, val in kwargs.items() if key in supported})


def _trainer_kwargs(
    *,
    model: Any,
    tokenizer: Any,
    peft_config: Any,
    train_dataset: Any,
    eval_dataset: Any,
    training_args: Any,
    max_length: int,
) -> dict[str, Any]:
    from trl import SFTTrainer

    kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "peft_config": peft_config,
        "dataset_text_field": "text",
        "max_seq_length": max_length,
        "max_length": max_length,
        "packing": False,
    }
    supported = set(inspect.signature(SFTTrainer).parameters)

    result: dict[str, Any] = {}
    for key, val in kwargs.items():
        if key in supported:
            result[key] = val

    if "processing_class" in supported:
        result["processing_class"] = tokenizer
    elif "tokenizer" in supported:
        result["tokenizer"] = tokenizer

    return result


def _latest_checkpoint(output_dir: Path) -> str | None:
    """Return the highest-numbered checkpoint-* directory."""
    if not output_dir.exists():
        return None
    checkpoints = [
        child
        for child in output_dir.iterdir()
        if child.is_dir()
        and child.name.startswith("checkpoint-")
        and child.name.removeprefix("checkpoint-").isdigit()
    ]
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda path: int(path.name.removeprefix("checkpoint-")))
    return str(checkpoints[-1])


def _resolve_resume(
    resume_flag: bool, resume_path: str | None, output_dir: Path, config_value: Any
) -> str | None:
    """Resolve --resume / --resume_from_checkpoint / config."""
    if resume_path:
        return resume_path
    if resume_flag:
        return _latest_checkpoint(output_dir)
    if config_value in {None, False, ""}:
        return None
    if config_value == "auto":
        return _latest_checkpoint(output_dir)
    return str(config_value)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _preflight_loss(trainer: Any) -> float:
    """Return the loss of one real training batch, before training starts.

    A non-finite forward is invisible in the logs: ``logging_nan_inf_filter``
    turns ``loss=nan`` into ``loss=0.0`` and the fp16 ``GradScaler`` silently
    skips every optimizer step, so the adapter never leaves its initial values.
    Checking one batch up front fails fast instead of after hours of GPU time.
    """
    import torch

    batch = next(iter(trainer.get_train_dataloader()))
    model = trainer.model
    was_training = model.training
    model.eval()
    try:
        inputs = trainer._prepare_inputs(batch)
        with torch.no_grad(), trainer.compute_loss_context_manager():
            loss = trainer.compute_loss(model, inputs)
        return float(loss.detach())
    finally:
        model.train(was_training)


def train(args: argparse.Namespace) -> int:
    """Run QLoRA fine-tuning."""
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTTrainer

    config = _load_yaml(args.config)
    seed = int(args.seed if args.seed is not None else _cfg(config, "seed", SEED))
    _set_seed(seed)

    model_name = args.model or _cfg(config, "model.base_model", BASE_MODEL)
    output_dir = Path(
        args.output_dir or _cfg(config, "training.output_dir", "out/qwen2.5-coder-1.5b-sql-lora")
    )
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir or _cfg(config, "data.output_dir", "data/processed"))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    train_file = Path(args.train_file or data_dir / "train.jsonl")
    val_file = Path(args.val_file or data_dir / "validation.jsonl")
    max_length = int(args.max_length or _cfg(config, "training.max_length", 384))

    # hardware sanity + honest messages
    print(f"[train] model={model_name}")
    print(f"[train] output_dir={output_dir}")
    print(
        f"[train] max_steps={args.max_steps if args.max_steps is not None else _cfg(config, 'training.max_steps', -1)}"
    )
    print(f"[train] max_length={max_length}")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA not available. QLoRA 4-bit requires a CUDA GPU. "
            "Fallbacks: Kaggle/Colab T4 (`bash setup_env.sh train`); "
            "CPU-only torch can run data prep/tests; no bf16 on GTX 1650."
        )
    capability = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    print(f"[train] GPU={name} capability={capability} fp16=True bf16=False")
    if capability < (7, 0):
        print("[train][warn] GPU compute capability < 7.0; bitsandbytes QLoRA may not work.")
    if capability < (8, 0):
        print("[train][note] No bf16 on this GPU; fp16 is used.")
    print(
        "[train] effective_batch_size="
        f"{1 * int(_cfg(config, 'training.gradient_accumulation_steps', 16))}"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=bool(_cfg(config, "model.trust_remote_code", False)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[train] loading 4-bit model {model_name} ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=_quantization_config(config),
        torch_dtype=torch.float16,
        trust_remote_code=bool(_cfg(config, "model.trust_remote_code", False)),
        device_map="auto",
        attn_implementation=str(_cfg(config, "model.attn_implementation", "sdpa")),
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    train_dataset = _load_json_dataset(train_file, tokenizer)
    eval_dataset = None
    if val_file.exists():
        eval_dataset = _load_json_dataset(val_file, tokenizer)
    else:
        print(f"[train][warn] no validation file at {val_file}; disabling eval")
        # TRL requires a strategy matching data; switch to no eval.
        # Keep script robust even if validation.jsonl is missing.
        eval_dataset = None

    training_args = _training_arguments(config, output_dir, args)
    if eval_dataset is None:
        # Cannot `eval_strategy=steps` without eval data.
        if hasattr(training_args, "eval_strategy"):
            training_args.eval_strategy = "no"
        if hasattr(training_args, "evaluation_strategy"):
            training_args.evaluation_strategy = "no"

    peft_config = _peft_config(config)
    trainer = SFTTrainer(
        **_trainer_kwargs(
            model=model,
            tokenizer=tokenizer,
            peft_config=peft_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            training_args=training_args,
            max_length=max_length,
        )
    )

    preflight = _preflight_loss(trainer)
    print(f"[train] preflight loss={preflight:.6f}")
    if not math.isfinite(preflight):
        raise RuntimeError(
            "Preflight loss is not finite: the forward pass produced NaN/inf. "
            "On Windows + torch 2.5.1 + GTX 1650 this happens with "
            "model.attn_implementation: eager in fp16.  Keep it set to sdpa "
            "in config/train.yaml (and keep training.fp16: false unless you "
            "have re-verified sdpa + autocast on your machine).  Do not merge "
            "such a run."
        )
    if preflight == 0.0:
        print("[train][warn] preflight loss is exactly 0.0; check labels before training")

    resume_from = _resolve_resume(
        resume_flag=args.resume,
        resume_path=args.resume_from_checkpoint,
        output_dir=output_dir,
        config_value=_cfg(config, "training.resume_from_checkpoint", None),
    )
    if resume_from:
        print(f"[train] resuming from checkpoint: {resume_from}")
    else:
        print("[train] starting from scratch (not resuming)")

    trainer.train(resume_from_checkpoint=resume_from)

    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"[train] saved final LoRA adapter + tokenizer to {final_dir}")
    print("[train] next: python train/merge_lora.py --config config/train.yaml")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="QLoRA 4-bit fine-tuning for Text2SQL.")
    parser.add_argument("--config", default=str(ROOT / "config" / "train.yaml"))
    parser.add_argument(
        "--model", default=None, help=f"Base model. Default {BASE_MODEL}. Smoke: {SMOKE_MODEL}."
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Override training.max_steps. 200 for smoke test.",
    )
    parser.add_argument(
        "--max_length", type=int, default=None, help="Override training.max_length (default 384)."
    )
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--val_file", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_train_epochs", type=float, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--gradient_checkpointing", type=int, default=None, help="1/0")
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument(
        "--resume", action="store_true", help="Resume from latest checkpoint in output_dir."
    )
    parser.add_argument(
        "--resume_from_checkpoint", default=None, help="Path to checkpoint-* or 'auto'."
    )
    args = parser.parse_args(argv)

    # normalize gradient_checkpointing CLI 1/0 -> bool
    if args.gradient_checkpointing is not None:
        args.gradient_checkpointing = bool(args.gradient_checkpointing)

    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
