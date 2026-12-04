"""Render the project architecture diagram as a PNG.

The diagram is documentation-only: it does not import the application, call a
model, or touch the database.  Run it from the repository root:

    .\.venv-train\Scripts\python.exe tools\make_architecture_diagram.py

Output: docs/architecture.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "architecture.png"

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

INK = "#0F172A"
MUTED = "#475569"
WHITE = "#FFFFFF"
CANVAS = "#F8FAFC"

TRAIN_FACE = "#E0F2FE"
TRAIN_EDGE = "#0284C7"
RUNTIME_FACE = "#F1F5F9"
RUNTIME_EDGE = "#334155"
EVAL_FACE = "#FEF3C7"
EVAL_EDGE = "#D97706"

SERVICE_FACE = "#E0E7FF"
SERVICE_EDGE = "#4F46E5"
PROMPT_FACE = "#FFFFFF"
PROMPT_EDGE = "#64748B"
SEMANTIC_FACE = "#F3E8FF"
SEMANTIC_EDGE = "#9333EA"
INFERENCE_FACE = "#CCFBF1"
INFERENCE_EDGE = "#0F766E"
GUARD_FACE = "#FEE2E2"
GUARD_EDGE = "#DC2626"
EXEC_FACE = "#DCFCE7"
EXEC_EDGE = "#16A34A"
DATA_FACE = "#FEF9C3"
DATA_EDGE = "#CA8A04"
RESULT_FACE = "#DBEAFE"
RESULT_EDGE = "#2563EB"
NEUTRAL_FACE = "#FFFFFF"
NEUTRAL_EDGE = "#94A3B8"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    face: str = NEUTRAL_FACE,
    edge: str = NEUTRAL_EDGE,
    title_size: float = 10.5,
    subtitle_size: float = 8.5,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.7",
        linewidth=1.4,
        facecolor=face,
        edgecolor=edge,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.70,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=INK,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.34,
            subtitle,
            ha="center",
            va="center",
            fontsize=subtitle_size,
            color=MUTED,
            linespacing=1.25,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=INK,
            zorder=4,
        )


def band(ax, x: float, y: float, w: float, h: float, label: str, *, face: str, edge: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=1.0",
        linewidth=1.2,
        facecolor=face,
        edgecolor=edge,
        alpha=0.72,
        zorder=0,
    )
    ax.add_patch(patch)
    ax.text(
        x + 1.2,
        y + h - 2.0,
        label,
        ha="left",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=edge,
        zorder=1,
    )


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#475569",
    dashed: bool = False,
    rad: float = 0.0,
    lw: float = 1.7,
    label: str | None = None,
    label_offset: tuple[float, float] = (0.0, 1.1),
    label_size: float = 7.5,
) -> None:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=lw,
        linestyle=(0, (4, 3)) if dashed else "solid",
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2,
        shrinkB=2,
        zorder=2,
    )
    ax.add_patch(patch)
    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=label_size,
            color=color,
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": CANVAS,
                "edgecolor": "none",
                "alpha": 0.92,
            },
            zorder=5,
        )


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

fig = plt.figure(figsize=(18, 11), dpi=200, facecolor=CANVAS)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

# Title
ax.text(
    50,
    97.6,
    "Text-to-SQL Assistant — Local-First Architecture",
    ha="center",
    va="center",
    fontsize=21,
    fontweight="bold",
    color=INK,
)
ax.text(
    50,
    94.8,
    "Fine-tuned Qwen2.5-Coder-1.5B  ·  GGUF Q4_K_M  ·  SQLGlot guardrails  ·  read-only SQLite  ·  no cloud LLM APIs",
    ha="center",
    va="center",
    fontsize=10.2,
    color=MUTED,
)

# ---------------------------------------------------------------------------
# Training / packaging lane
# ---------------------------------------------------------------------------

band(ax, 2, 80.5, 96, 12.5, "OFFLINE TRAINING & PACKAGING", face=TRAIN_FACE, edge=TRAIN_EDGE)

train_y = 82.4
train_h = 7.2
train_w = 17.0
train_xs = [3.5, 23.0, 42.5, 62.0, 81.5]

box(
    ax,
    train_xs[0],
    train_y,
    train_w,
    train_h,
    "Dataset",
    "b-mc2/sql-create-context\n78,577 usable examples",
    face=WHITE,
    edge=TRAIN_EDGE,
)
box(
    ax,
    train_xs[1],
    train_y,
    train_w,
    train_h,
    "data/prepare_data.py",
    "seed 42 · fixed splits\n3,800 train / 200 val / 300 test\nChatML JSONL",
    face=WHITE,
    edge=TRAIN_EDGE,
)
box(
    ax,
    train_xs[2],
    train_y,
    train_w,
    train_h,
    "train/finetune_qlora.py",
    "Qwen2.5-Coder-1.5B\nQLoRA 4-bit nf4 + LoRA\nGTX 1650",
    face=WHITE,
    edge=TRAIN_EDGE,
)
box(
    ax,
    train_xs[3],
    train_y,
    train_w,
    train_h,
    "Merge + quantize",
    "train/merge_lora.py\nFP16 merge → GGUF\nQ4_K_M",
    face=WHITE,
    edge=TRAIN_EDGE,
)
box(
    ax,
    train_xs[4],
    train_y,
    train_w,
    train_h,
    "Local model artifact",
    "out/gguf/\nqwen2.5-coder-1.5b-\nsql-q4_k_m.gguf",
    face=INFERENCE_FACE,
    edge=INFERENCE_EDGE,
)

for left, right in zip(train_xs, train_xs[1:]):
    arrow(
        ax,
        (left + train_w + 0.2, train_y + train_h / 2),
        (right - 0.2, train_y + train_h / 2),
        color=TRAIN_EDGE,
        lw=1.5,
    )

# ---------------------------------------------------------------------------
# Runtime lane
# ---------------------------------------------------------------------------

band(
    ax,
    2,
    26.5,
    96,
    51.5,
    "ONLINE QUERY PIPELINE — LOCAL ONLY",
    face=RUNTIME_FACE,
    edge=RUNTIME_EDGE,
)

# Main horizontal flow
main_y = 47.0
main_h = 14.0
box(
    ax,
    3.5,
    main_y,
    13.0,
    main_h,
    "Streamlit UI",
    "app/streamlit_app.py\n\nquestion + schema\nSQL preview · results\nvalidation · semantic trace",
    face=RESULT_FACE,
    edge=RESULT_EDGE,
)
box(
    ax,
    19.0,
    main_y,
    16.0,
    main_h,
    "app_core/service.py",
    "ask() orchestrator\n\noptional metadata\nschema linking\nclarification\nAskResult",
    face=SERVICE_FACE,
    edge=SERVICE_EDGE,
)
box(
    ax,
    37.5,
    main_y,
    15.5,
    main_h,
    "app_core/prompts.py",
    "ChatML system + user\n\n4 prompt modes\nbaseline byte-identical\nwhen semantic is off",
    face=PROMPT_FACE,
    edge=PROMPT_EDGE,
)
box(
    ax,
    55.5,
    main_y,
    17.0,
    main_h,
    "app_core/inference.py",
    "local GGUF via\nllama-cpp-python\n\ntemperature=0\nmax_tokens=256\nRLock: one at a time",
    face=INFERENCE_FACE,
    edge=INFERENCE_EDGE,
)
box(
    ax,
    75.0,
    main_y,
    21.5,
    main_h,
    "app_core/guardrails.py :: check_sql",
    "SQLGlot AST validation\n\none SELECT · no DDL/DML\nidentifier / CTE / alias checks",
    face=GUARD_FACE,
    edge=GUARD_EDGE,
)

# Optional semantic layer, above service/prompts
box(
    ax,
    19.0,
    64.5,
    34.0,
    11.5,
    "Optional semantic layer",
    "metadata/demo_inventory.json  →  validate_against_schema()\nschema linking + relationship expansion\nmodel-free clarification  →  compact prompt context",
    face=SEMANTIC_FACE,
    edge=SEMANTIC_EDGE,
)

# Execution row
exec_y = 30.0
exec_h = 10.0
box(
    ax,
    37.5,
    exec_y,
    15.5,
    exec_h,
    "data/fake_db.py",
    "deterministic synthetic SQLite\n6,000 rows/table",
    face=DATA_FACE,
    edge=DATA_EDGE,
)
box(
    ax,
    55.5,
    exec_y,
    17.0,
    exec_h,
    "execute_readonly()",
    "fresh in-memory SQLite\nPRAGMA query_only\ntimeout · row cap 1,000",
    face=EXEC_FACE,
    edge=EXEC_EDGE,
)
box(
    ax,
    75.0,
    exec_y,
    21.5,
    exec_h,
    "AskResult",
    "rows + row count\nvalidation verdict\nsemantic trace / warnings",
    face=RESULT_FACE,
    edge=RESULT_EDGE,
)

# Retry loop badge / agent outline
agent_outline = FancyBboxPatch(
    (54.0, 28.5),
    43.5,
    34.0,
    boxstyle="round,pad=0.0,rounding_size=1.0",
    linewidth=1.1,
    linestyle=(0, (5, 4)),
    facecolor="none",
    edgecolor="#7C3AED",
    zorder=1,
)
ax.add_patch(agent_outline)
ax.text(
    55.0,
    61.2,
    "app_core/agent.py — generate → validate → execute → retry (≤2)",
    ha="left",
    va="center",
    fontsize=7.8,
    color="#6D28D9",
    fontweight="bold",
    bbox={
        "boxstyle": "round,pad=0.2",
        "facecolor": RUNTIME_FACE,
        "edgecolor": "none",
        "alpha": 0.95,
    },
    zorder=5,
)

# Training artifact feeds runtime inference
arrow(
    ax,
    (90.0, 82.2),
    (64.0, 61.2),
    color=INFERENCE_EDGE,
    dashed=True,
    rad=-0.08,
    label="local GGUF",
    label_offset=(-3.0, 1.0),
)

# Runtime arrows
arrow(
    ax,
    (16.5, main_y + main_h / 2),
    (18.8, main_y + main_h / 2),
    label="question\n+ schema",
    label_offset=(0.0, 2.0),
)
arrow(
    ax,
    (35.0, main_y + main_h / 2),
    (37.3, main_y + main_h / 2),
    label="mode",
    label_offset=(0.0, 1.5),
)
arrow(
    ax,
    (53.0, main_y + main_h / 2),
    (55.3, main_y + main_h / 2),
    label="messages",
    label_offset=(0.0, 1.5),
)
arrow(
    ax,
    (72.5, main_y + main_h / 2),
    (74.8, main_y + main_h / 2),
    label="SQL text",
    label_offset=(0.0, 1.5),
)

# Optional semantic wiring
arrow(
    ax,
    (27.0, main_y + main_h),
    (27.0, 64.3),
    color=SEMANTIC_EDGE,
    dashed=True,
    label="opt-in",
    label_offset=(-2.0, 0.0),
)
arrow(
    ax,
    (45.0, 64.3),
    (45.0, main_y + main_h),
    color=SEMANTIC_EDGE,
    dashed=True,
    label="linked DDL\n+ context",
    label_offset=(5.0, 0.0),
)

# Validation outcome
arrow(
    ax,
    (85.7, main_y),
    (64.0, exec_y + exec_h),
    color=EXEC_EDGE,
    rad=0.0,
    label="accepted",
    label_offset=(4.0, -1.0),
)
arrow(
    ax,
    (85.7, main_y),
    (64.0, main_y),
    color=GUARD_EDGE,
    dashed=True,
    rad=0.42,
    label="rejected → retry ≤2",
    label_offset=(8.0, 4.2),
)

# Execution
arrow(
    ax,
    (53.0, exec_y + exec_h / 2),
    (55.3, exec_y + exec_h / 2),
    label="synthetic DB",
    label_offset=(0.0, 1.4),
)
arrow(
    ax,
    (72.5, exec_y + exec_h / 2),
    (74.8, exec_y + exec_h / 2),
    label="rows + verdict",
    label_offset=(0.0, 1.4),
)
arrow(
    ax,
    (85.7, exec_y),
    (9.0, main_y),
    color=RESULT_EDGE,
    dashed=True,
    rad=-0.16,
    label="AskResult → Streamlit UI",
    label_offset=(2.6, -9.0),
)

# ---------------------------------------------------------------------------
# Evaluation / artifacts lane
# ---------------------------------------------------------------------------

band(
    ax, 2, 4.0, 96, 20.5, "OFFLINE EVALUATION & RECORDED ARTIFACTS", face=EVAL_FACE, edge=EVAL_EDGE
)

eval_y = 6.8
eval_h = 10.5
box(
    ax,
    3.5,
    eval_y,
    21.0,
    eval_h,
    "eval/evaluate.py",
    "execution accuracy\nexact match · valid SQL\ncharts + per-example JSON",
    face=WHITE,
    edge=EVAL_EDGE,
)
box(
    ax,
    27.0,
    eval_y,
    21.0,
    eval_h,
    "eval/benchmark_quant.py",
    "FP16 vs Q4_K_M\nlatency · size · tokens/s",
    face=WHITE,
    edge=EVAL_EDGE,
)
box(
    ax,
    50.5,
    eval_y,
    21.0,
    eval_h,
    "eval/semantic_eval.py",
    "14-case semantic regression\nmodel_called=false\nsql_executed=false",
    face=WHITE,
    edge=EVAL_EDGE,
)
box(
    ax,
    74.0,
    eval_y,
    22.5,
    eval_h,
    "results/ + report/report.md",
    "summary.csv · JSON · charts\nsemantic_v1 artifacts\nrecorded metrics",
    face=RESULT_FACE,
    edge=RESULT_EDGE,
)

arrow(ax, (24.5, eval_y + eval_h / 2), (26.8, eval_y + eval_h / 2), color=EVAL_EDGE, lw=1.5)
arrow(ax, (48.0, eval_y + eval_h / 2), (50.3, eval_y + eval_h / 2), color=EVAL_EDGE, lw=1.5)
arrow(ax, (71.5, eval_y + eval_h / 2), (73.8, eval_y + eval_h / 2), color=EVAL_EDGE, lw=1.5)
arrow(
    ax,
    (85.7, 26.2),
    (85.7, 17.5),
    color=EVAL_EDGE,
    dashed=True,
    label="same pipeline\nfor evaluation",
    label_offset=(8.5, 0.0),
)

# Footer
ax.text(
    50,
    2.0,
    "Source: README.md · report/report.md · app_core/ · app/ · data/ · train/ · eval/",
    ha="center",
    va="center",
    fontsize=7.5,
    color="#64748B",
)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200, facecolor=CANVAS, bbox_inches="tight", pad_inches=0.2)
plt.close(fig)
print(f"wrote {OUT}")
