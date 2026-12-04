"""Minimal Text-to-SQL interface.

The user provides a database schema and a natural-language question; the app
returns one SQL query, validates it with the guardrails, and runs it on a
read-only in-memory sandbox.  Inference, validation and execution live in
``app_core``; this file is presentation only.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app_core.guardrails import UNANSWERABLE
from app_core.inference import GenerationConfig, load_model
from app_core.semantic import (
    SemanticMetadata,
    load_metadata,
    validate_against_schema,
)
from app_core.service import AskResult, ask, default_gguf_path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_CTX = int(os.environ.get("N_CTX", "2048"))
N_THREADS = int(os.environ["N_THREADS"]) if os.environ.get("N_THREADS") else None
N_GPU_LAYERS = int(os.environ.get("N_GPU_LAYERS", "0"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "256"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))
DEMO_ROWS_PER_TABLE = int(os.environ.get("DEMO_ROWS_PER_TABLE", "6000"))
DEMO_ROW_CAP = int(os.environ.get("DEMO_ROW_CAP", "1000"))
DEMO_TIMEOUT_SECONDS = float(os.environ.get("DEMO_TIMEOUT_SECONDS", "5.0"))
MODEL_FILE = os.environ.get("MODEL_FILE", "qwen2.5-coder-1.5b-sql-q4_k_m.gguf")
MODEL_REPO = os.environ.get("MODEL_REPO", "").strip()
MODEL_CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", str(ROOT / ".cache" / "models")))
SEMANTIC_METADATA_PATH = Path(
    os.environ.get(
        "SEMANTIC_METADATA_PATH",
        str(ROOT / "metadata" / "demo_inventory.json"),
    )
).expanduser()

DEFAULT_SCHEMA = """CREATE TABLE inv_detail (
    id INTEGER PRIMARY KEY,
    item_name TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    supplier_id INTEGER REFERENCES suppliers(id),
    received_on DATE
);
CREATE TABLE suppliers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT
);"""

EXAMPLE_QUESTIONS = (
    ("PC data", "Show all the PC data."),
    ("Item value", "What is the total inventory value for each item?"),
    ("Top supplier", "Which supplier has the highest total inventory value?"),
)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def _resolve_model_path() -> Path:
    """MODEL_PATH -> local out/gguf default -> optional HF download."""
    env_path = os.environ.get("MODEL_PATH")
    if env_path:
        path = Path(env_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"MODEL_PATH does not exist: {path}")
        return path

    local = default_gguf_path(ROOT)
    if local.is_file():
        return local

    if MODEL_REPO and "your-hf-user" not in MODEL_REPO:
        from huggingface_hub import hf_hub_download

        MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return Path(
            hf_hub_download(
                repo_id=MODEL_REPO,
                filename=MODEL_FILE,
                cache_dir=str(MODEL_CACHE_DIR),
                token=os.environ.get("HF_TOKEN"),
            )
        )

    raise FileNotFoundError("No SQL model is available for this deployment.")


@st.cache_resource(show_spinner="Loading the SQL model...")
def _load_cached_model() -> Any:
    path = _resolve_model_path()
    return load_model(
        path,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        n_gpu_layers=N_GPU_LAYERS,
        verbose=False,
    )


def _generation_config() -> GenerationConfig:
    return GenerationConfig(
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        n_gpu_layers=N_GPU_LAYERS,
        seed=42,
    )


@st.cache_resource(show_spinner=False)
def _load_semantic_metadata_cached(
    path: str,
    mtime_ns: int,
    size: int,
) -> SemanticMetadata | None:
    """Load metadata for one on-disk version; a bad file is non-fatal."""
    del mtime_ns, size  # cache-key inputs only
    metadata_path = Path(path)
    if not metadata_path.is_file():
        return None
    try:
        return load_metadata(metadata_path)
    except Exception:
        return None


def _load_semantic_metadata() -> SemanticMetadata | None:
    """Load metadata, refreshing automatically when the JSON file changes."""
    try:
        stat = SEMANTIC_METADATA_PATH.stat()
    except OSError:
        return None
    return _load_semantic_metadata_cached(
        str(SEMANTIC_METADATA_PATH),
        stat.st_mtime_ns,
        stat.st_size,
    )


def _metadata_for_schema(
    metadata: SemanticMetadata | None,
    schema: str,
) -> tuple[SemanticMetadata | None, list[Any]]:
    """Enable metadata only when it matches the current schema."""
    if metadata is None:
        return None, []
    issues = validate_against_schema(metadata, schema)
    if issues:
        return None, list(issues)
    return metadata, []


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #070b16;
  --line: rgba(148, 163, 184, 0.16);
  --muted: #94a3b8;
  --violet: #8b5cf6;
  --cyan: #22d3ee;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
  background:
    radial-gradient(900px 520px at 12% -12%, rgba(124, 58, 237, 0.30), transparent 62%),
    radial-gradient(780px 480px at 92% -4%, rgba(34, 211, 238, 0.18), transparent 58%),
    radial-gradient(720px 520px at 52% 112%, rgba(236, 72, 153, 0.10), transparent 62%),
    var(--bg);
  background-attachment: fixed;
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

.block-container {
  max-width: 1080px;
  padding-top: 1.4rem;
  padding-bottom: 3rem;
}

/* ---------- hero ---------- */
.hero { text-align: center; padding: 0.2rem 0 0.1rem; }

.hero-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.38rem 0.72rem;
  border: 1px solid rgba(52, 211, 153, 0.22);
  background: rgba(16, 185, 129, 0.08);
  color: #a7f3d0;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.hero-badge .dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #34d399;
  box-shadow: 0 0 12px rgba(52, 211, 153, 0.9);
}
.hero-badge.off {
  border-color: rgba(248, 113, 113, 0.25);
  background: rgba(239, 68, 68, 0.08);
  color: #fecaca;
}
.hero-badge.off .dot {
  background: #f87171;
  box-shadow: 0 0 12px rgba(248, 113, 113, 0.9);
}

.hero-icon {
  width: 52px;
  height: 52px;
  margin: 0.85rem auto 0.7rem;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 23px;
  border-radius: 16px;
  background: linear-gradient(145deg, rgba(139, 92, 246, 0.22), rgba(34, 211, 238, 0.10));
  border: 1px solid rgba(148, 163, 184, 0.20);
  box-shadow: 0 12px 40px rgba(124, 58, 237, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.08);
}

.hero h1 {
  margin: 0;
  color: #f8fafc;
  font-size: clamp(1.95rem, 4.4vw, 2.9rem);
  font-weight: 800;
  letter-spacing: -0.045em;
  line-height: 1.06;
}
.hero h1 .grad {
  background: linear-gradient(92deg, #c4b5fd 0%, #8b5cf6 35%, #22d3ee 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.hero p {
  max-width: 620px;
  margin: 0.8rem auto 0;
  color: var(--muted);
  font-size: 0.98rem;
  line-height: 1.6;
}

/* ---------- form card ---------- */
.st-key-form_card {
  margin-top: 1.2rem;
  padding: 1.35rem 1.35rem 1.2rem;
  border: 1px solid var(--line);
  border-radius: 24px;
  background: linear-gradient(180deg, rgba(17, 24, 39, 0.82), rgba(9, 14, 26, 0.88));
  box-shadow: 0 24px 80px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.04);
  backdrop-filter: blur(18px);
}

.section-label {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  color: #e2e8f0;
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  margin: 0 0 0.55rem;
}
.section-label .num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  border-radius: 8px;
  background: rgba(139, 92, 246, 0.16);
  border: 1px solid rgba(139, 92, 246, 0.28);
  color: #c4b5fd;
  font-size: 0.66rem;
  letter-spacing: 0;
}
.section-hint {
  color: #64748b;
  font-size: 0.79rem;
  line-height: 1.5;
  margin: 0.45rem 0 0;
}

.st-key-reset_schema button {
  min-height: 28px !important;
  height: 28px !important;
  padding: 0 0.55rem !important;
  border-radius: 8px !important;
  font-size: 0.72rem !important;
}

/* ---------- inputs ---------- */
div[data-testid="stTextArea"] textarea {
  background: rgba(2, 6, 23, 0.68) !important;
  color: #e2e8f0 !important;
  border: 1px solid rgba(148, 163, 184, 0.18) !important;
  border-radius: 14px !important;
  font-size: 0.92rem !important;
  line-height: 1.55 !important;
  padding: 0.8rem 0.9rem !important;
  transition: border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease;
}
div[data-testid="stTextArea"] textarea:hover {
  border-color: rgba(148, 163, 184, 0.30) !important;
}
div[data-testid="stTextArea"] textarea:focus {
  background: rgba(2, 6, 23, 0.88) !important;
  border-color: rgba(139, 92, 246, 0.72) !important;
  box-shadow: 0 0 0 4px rgba(139, 92, 246, 0.14) !important;
}
div[data-testid="stTextArea"] textarea::placeholder { color: #475569 !important; }
div[data-testid="stTextArea"] label {
  color: #cbd5e1 !important;
  font-weight: 600 !important;
  font-size: 0.84rem !important;
}

.st-key-schema_box textarea {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
  font-size: 0.80rem !important;
  line-height: 1.6 !important;
}
.st-key-question_box textarea {
  font-size: 1rem !important;
}

/* ---------- buttons ---------- */
div[data-testid="stButton"] button {
  border-radius: 12px !important;
  font-weight: 600 !important;
  transition: transform 0.15s ease, box-shadow 0.15s ease, background 0.15s ease,
    border-color 0.15s ease;
}
div[data-testid="stButton"] button[kind="primary"],
div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(92deg, #7c3aed, #8b5cf6 45%, #06b6d4) !important;
  color: #ffffff !important;
  border: 0 !important;
  box-shadow: 0 10px 30px rgba(124, 58, 237, 0.32);
}
div[data-testid="stButton"] button[kind="primary"]:hover,
div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {
  transform: translateY(-1px);
  box-shadow: 0 14px 38px rgba(124, 58, 237, 0.45);
}
div[data-testid="stButton"] button[kind="primary"]:active,
div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:active {
  transform: translateY(0);
}
div[data-testid="stButton"] button:disabled {
  opacity: 0.45 !important;
  cursor: not-allowed !important;
  box-shadow: none !important;
}
div[data-testid="stButton"] button[kind="secondary"],
div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"] {
  background: rgba(148, 163, 184, 0.07) !important;
  color: #cbd5e1 !important;
  border: 1px solid rgba(148, 163, 184, 0.18) !important;
}
div[data-testid="stButton"] button[kind="secondary"]:hover,
div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover {
  background: rgba(148, 163, 184, 0.12) !important;
  border-color: rgba(148, 163, 184, 0.30) !important;
}

/* ---------- example chips ---------- */
.st-key-examples div[data-testid="stCaption"] {
  color: #64748b !important;
  font-size: 0.70rem !important;
  margin-bottom: 0.35rem !important;
}
.st-key-examples div[data-testid="stButton"] button {
  background: rgba(148, 163, 184, 0.06) !important;
  border: 1px solid rgba(148, 163, 184, 0.14) !important;
  color: #94a3b8 !important;
  font-size: 0.76rem !important;
  font-weight: 500 !important;
  padding: 0.35rem 0.6rem !important;
  min-height: 0 !important;
  border-radius: 999px !important;
  white-space: nowrap !important;
  overflow: hidden;
  text-overflow: ellipsis;
}
.st-key-examples div[data-testid="stButton"] button:hover {
  color: #e2e8f0 !important;
  border-color: rgba(139, 92, 246, 0.50) !important;
  background: rgba(139, 92, 246, 0.10) !important;
}

/* ---------- result card ---------- */
.st-key-result_card {
  margin-top: 1.25rem;
  padding: 1.25rem 1.35rem;
  border: 1px solid var(--line);
  border-radius: 24px;
  background: linear-gradient(180deg, rgba(17, 24, 39, 0.78), rgba(9, 14, 26, 0.86));
  box-shadow: 0 24px 70px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.04);
  backdrop-filter: blur(16px);
}

.result-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  margin-bottom: 0.2rem;
}
.result-head .section-label { margin: 0; }
.result-status {
  font-size: 0.70rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  padding: 0.3rem 0.55rem;
  border-radius: 999px;
}
.result-status.ok {
  color: #a7f3d0;
  background: rgba(16, 185, 129, 0.10);
  border: 1px solid rgba(52, 211, 153, 0.25);
}
.result-status.warn {
  color: #fde68a;
  background: rgba(245, 158, 11, 0.10);
  border: 1px solid rgba(245, 158, 11, 0.25);
}
.result-status.err {
  color: #fecaca;
  background: rgba(239, 68, 68, 0.10);
  border: 1px solid rgba(248, 113, 113, 0.25);
}

.validation-ok {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  margin-top: 0.65rem;
  padding: 0.3rem 0.6rem;
  border-radius: 999px;
  color: #a7f3d0;
  background: rgba(16, 185, 129, 0.08);
  border: 1px solid rgba(52, 211, 153, 0.20);
  font-size: 0.76rem;
  font-weight: 600;
}

.result-sub {
  color: #94a3b8;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin: 0.95rem 0 0.4rem;
}

div[data-testid="stCode"] {
  border: 1px solid rgba(148, 163, 184, 0.14) !important;
  border-radius: 16px !important;
  background: rgba(2, 6, 23, 0.78) !important;
  overflow: hidden;
}
div[data-testid="stCode"] pre { background: transparent !important; }
div[data-testid="stCode"] code {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
  font-size: 0.86rem !important;
}

div[data-testid="stAlert"] {
  border-radius: 14px !important;
}
div[data-testid="stDataFrame"] {
  border: 1px solid rgba(148, 163, 184, 0.14) !important;
  border-radius: 16px !important;
  overflow: hidden;
}
/* Hide Streamlit's built-in table toolbar (including "Download as CSV"). */
div[data-testid="stDataFrame"] div[data-testid="stElementToolbar"] {
  display: none !important;
}
div[data-testid="stSpinner"] { color: #a78bfa; }

/* ---------- misc ---------- */
.empty-hint {
  margin-top: 1.2rem;
  text-align: center;
  color: #64748b;
  font-size: 0.9rem;
  padding: 1.1rem;
  border: 1px dashed rgba(148, 163, 184, 0.18);
  border-radius: 16px;
  background: rgba(15, 23, 42, 0.35);
}
.app-footer {
  margin-top: 2.2rem;
  text-align: center;
  color: #475569;
  font-size: 0.76rem;
  letter-spacing: 0.02em;
}
.app-footer .sep { color: #334155; margin: 0 0.5rem; }

@media (max-width: 768px) {
  .block-container { padding: 1rem 0.75rem 2rem; }
  .hero h1 { font-size: 2rem; }
  .hero p { font-size: 0.94rem; }
  .hero-icon { width: 44px; height: 44px; margin: 0.7rem auto 0.6rem; font-size: 20px; }
  .st-key-form_card, .st-key-result_card { padding: 1rem; border-radius: 18px; }
  .st-key-examples div[data-testid="stButton"] button {
    font-size: 0.72rem !important;
    padding: 0.3rem 0.45rem !important;
  }
}
</style>
"""


def _render_header(ready: bool) -> None:
    badge_class = "" if ready else " off"
    status = "Local model ready" if ready else "Model unavailable"
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-badge{badge_class}"><span class="dot"></span>{status} · no API keys</div>
          <div class="hero-icon">🗄️</div>
          <h1>Ask your data. <span class="grad">Get SQL.</span></h1>
          <p>Describe what you need in plain English. The query is validated
          against your schema and run in a read-only sandbox — nothing leaves
          your machine.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Result rendering
# ---------------------------------------------------------------------------


def _clear_clarification_state() -> None:
    st.session_state.pop("clarification_selection", None)
    st.session_state.pop("clarification_rule", None)


def _clear() -> None:
    st.session_state.pop("last_result", None)
    st.session_state.pop("auto_generate", None)
    _clear_clarification_state()
    st.session_state["question"] = ""


def _set_question(text: str) -> None:
    st.session_state["question"] = text
    st.session_state["auto_generate"] = True
    st.session_state.pop("last_result", None)
    _clear_clarification_state()


def _reset_schema() -> None:
    st.session_state["schema"] = DEFAULT_SCHEMA
    st.session_state.pop("auto_generate", None)
    st.session_state.pop("last_result", None)
    _clear_clarification_state()


def _render_clarification(result: AskResult) -> None:
    clarification = result.clarification
    if clarification is None or not clarification.needs_clarification:
        return
    request = clarification.first_unresolved
    if request is None:
        return

    st.markdown('<div class="result-sub">Clarification</div>', unsafe_allow_html=True)
    st.warning(request.question)
    options = [option.label for option in request.options]
    if not options:
        st.info("No selectable interpretations were configured for this ambiguity.")
        return

    choice = st.radio(
        "Choose one interpretation",
        options,
        key=f"clarification_choice_{request.rule}",
        help=(
            "The selection is passed to the model as context; it does not bypass SQL validation."
        ),
    )
    with st.expander("What do these interpretations mean?", expanded=False):
        for option in request.options:
            st.markdown(f"- **{option.label}** — {option.definition}")

    if st.button(
        "Continue with this interpretation",
        key=f"clarification_submit_{request.rule}",
        type="primary",
        use_container_width=True,
    ):
        st.session_state["clarification_selection"] = choice
        st.session_state["clarification_rule"] = request.rule
        st.session_state["auto_generate"] = True
        st.rerun()

    st.caption(
        "The model still has to produce a valid query. Clarification does not "
        "guarantee semantic correctness."
    )


def _render_semantic_trace(result: AskResult) -> None:
    linked = result.linked_schema
    clarification = result.clarification
    if (
        linked is None
        and not result.semantic_context
        and not result.semantic_warnings
        and clarification is None
    ):
        return

    with st.expander("Semantic trace", expanded=False):
        if clarification is not None and clarification.requests:
            st.markdown("**Clarification**")
            for request in clarification.requests:
                if request.resolved_option is not None:
                    st.caption(f"{request.rule}: {request.resolved_option.label}")
                else:
                    st.caption(f"{request.rule}: unresolved")

        if linked is not None:
            st.markdown("**Schema linking**")
            metrics = st.columns(3)
            metrics[0].metric("Prompt tables", linked.table_count)
            metrics[1].metric("Prompt columns", linked.column_count)
            metrics[2].metric("Matched terms", len(linked.matched_terms))
            st.caption("Tables: " + (", ".join(linked.tables) or "(full schema)"))
            if linked.matched_terms:
                st.caption("Matched terms: " + ", ".join(linked.matched_terms))
            if linked.matched_definitions:
                st.caption("Definitions: " + ", ".join(linked.matched_definitions))
            if linked.fallback:
                st.caption("Fallback: " + (linked.fallback_reason or "full schema"))
            if linked.relationships:
                joins = "; ".join(
                    relationship.join_condition
                    or (
                        f"{relationship.from_table}.{relationship.from_column} = "
                        f"{relationship.to_table}.{relationship.to_column}"
                    )
                    for relationship in linked.relationships
                )
                st.caption("Relationships: " + joins)
            if linked.ddl and not linked.fallback:
                st.markdown("**Linked DDL**")
                st.code(linked.ddl, language="sql")

        if result.semantic_context:
            st.markdown("**Prompt context**")
            st.code(result.semantic_context, language="text")

        if result.semantic_warnings:
            st.markdown("**Advisory warnings**")
            for warning in result.semantic_warnings:
                st.warning(warning)
            st.caption("Semantic warnings are heuristic and are not a correctness guarantee.")


def _render_metadata_explorer(
    metadata: SemanticMetadata | None,
    issues: list[Any],
) -> None:
    if metadata is None:
        return

    with st.expander("Semantic metadata explorer", expanded=False):
        if issues:
            st.warning("This metadata is not active for the current schema.")
            for issue in issues[:6]:
                st.caption(f"{issue.path}: {issue.message}")
            if len(issues) > 6:
                st.caption(f"... and {len(issues) - 6} more issue(s).")
        else:
            st.success("Active for the current schema.")

        st.caption(
            f"{len(metadata.tables)} table(s) · "
            f"{len(metadata.relationships)} relationship(s) · "
            f"{len(metadata.business_definitions)} definition(s) · "
            f"{len(metadata.ambiguities)} ambiguity rule(s)"
        )

        for table in metadata.tables.values():
            description = table.description or table.purpose
            st.markdown(f"**`{table.name}`** — {description or 'No description.'}")
            if table.synonyms:
                st.caption("Synonyms: " + ", ".join(table.synonyms))
            for column in table.columns.values():
                detail = column.description or column.business_meaning
                suffix = f" — {detail}" if detail else ""
                st.caption(f"`{column.name}`{suffix}")

        if metadata.relationships:
            st.markdown("**Relationships**")
            for relationship in metadata.relationships:
                condition = relationship.join_condition or (
                    f"{relationship.from_table}.{relationship.from_column} = "
                    f"{relationship.to_table}.{relationship.to_column}"
                )
                description = f" — {relationship.description}" if relationship.description else ""
                st.caption(f"`{condition}`{description}")

        if metadata.business_definitions:
            st.markdown("**Business definitions**")
            for definition in metadata.business_definitions.values():
                st.caption(f"`{definition.name}` — {definition.definition}")

        if metadata.ambiguities:
            st.markdown("**Ambiguity rules**")
            for rule in metadata.ambiguities.values():
                st.caption(f"`{rule.name}` — {rule.question}")


def _render_result(result: AskResult) -> None:
    clarification_pending = (
        result.clarification is not None and result.clarification.needs_clarification
    )
    if clarification_pending:
        status_class, status_label = "warn", "Clarification"
    elif result.ok:
        status_class, status_label = "ok", "Success"
    elif result.verdict is not None and result.verdict.reason == UNANSWERABLE:
        status_class, status_label = "warn", "Unanswerable"
    else:
        status_class, status_label = "err", "Error"
    st.markdown(
        f"""
        <div class="result-head">
          <div class="section-label"><span class="num">03</span> Output</div>
          <span class="result-status {status_class}">{status_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if (
        result.error
        and (result.verdict is None or result.verdict.ok)
        and not (clarification_pending and result.error.startswith("Clarification required"))
    ):
        st.error(result.error)

    _render_clarification(result)

    if result.sql:
        st.markdown('<div class="result-sub">SQL query</div>', unsafe_allow_html=True)
        st.code(result.sql, language="sql")

    verdict = result.verdict
    if verdict is not None:
        if verdict.ok:
            st.markdown(
                '<div class="validation-ok">✓ Validated against schema</div>',
                unsafe_allow_html=True,
            )
        elif verdict.reason == UNANSWERABLE:
            st.warning("This question cannot be answered from the provided schema.")
        else:
            st.error(f"The query was rejected: {verdict.reason}")
            if verdict.hallucinated_identifiers:
                names = ", ".join(f"`{name}`" for name in verdict.hallucinated_identifiers)
                st.markdown(f"Unknown identifiers: {names}")

    if result.execution is not None:
        execution = result.execution
        frame = pd.DataFrame(execution.rows, columns=execution.columns)
        st.markdown('<div class="result-sub">Result</div>', unsafe_allow_html=True)
        if frame.empty:
            st.info("The query ran successfully and returned no rows.")
        else:
            table_height = 420 if len(frame) > 12 else None
            st.dataframe(
                frame,
                hide_index=True,
                use_container_width=True,
                height=table_height,
            )
        caption = f"{execution.row_count} row(s)"
        if execution.truncated:
            caption += f" · truncated at {execution.row_cap}"
        st.caption(caption)
    elif result.ok is False and verdict is not None and verdict.ok:
        st.info("The query is valid, but it did not execute. See the error above.")

    _render_semantic_trace(result)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Text to SQL",
        page_icon="🗄️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    model: Any | None = None
    model_error: str | None = None
    try:
        model = _load_cached_model()
    except Exception as exc:  # surfaced without exposing deployment details
        model_error = str(exc)

    _render_header(ready=model is not None)

    if model_error:
        st.warning("The SQL model is not available right now. Please try again later.")

    semantic_metadata = _load_semantic_metadata()
    active_metadata: SemanticMetadata | None = None
    metadata_issues: list[Any] = []

    with st.container(key="form_card"):
        left, right = st.columns([1.05, 1], gap="large")

        with left:
            schema_header = st.columns([1, 0.22], gap="small")
            with schema_header[0]:
                st.markdown(
                    '<div class="section-label"><span class="num">01</span> Schema</div>',
                    unsafe_allow_html=True,
                )
            with schema_header[1]:
                st.button(
                    "Reset",
                    key="reset_schema",
                    on_click=_reset_schema,
                    help="Restore the sample schema",
                    use_container_width=True,
                )
            with st.container(key="schema_box"):
                schema = st.text_area(
                    "Schema (CREATE TABLE statements)",
                    value=DEFAULT_SCHEMA,
                    height=320,
                    key="schema",
                    label_visibility="collapsed",
                )
            active_metadata, metadata_issues = _metadata_for_schema(
                semantic_metadata,
                schema,
            )
            st.markdown(
                f'<div class="section-hint">Only tables and columns in this schema can be queried. '
                f"Sandbox: {DEMO_ROWS_PER_TABLE:,} rows/table · results capped at "
                f"{DEMO_ROW_CAP:,}.</div>",
                unsafe_allow_html=True,
            )
            if semantic_metadata is not None:
                if active_metadata is not None:
                    st.caption(
                        "Semantic metadata active · "
                        f"{len(active_metadata.tables)} table(s) described."
                    )
                else:
                    st.caption(
                        "Semantic metadata is inactive for this schema; the baseline "
                        "prompt will be used."
                    )

        with right:
            st.markdown(
                '<div class="section-label"><span class="num">02</span> Question</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="question_box"):
                question = st.text_area(
                    "Question",
                    key="question",
                    height=132,
                    placeholder="e.g. Show all the PC data.",
                    label_visibility="collapsed",
                )
            st.markdown(
                '<div class="section-hint">Ask in plain English. Generation and execution stay local.</div>',
                unsafe_allow_html=True,
            )

            with st.container(key="examples"):
                st.caption("Try an example · one click runs it")
                example_columns = st.columns(len(EXAMPLE_QUESTIONS))
                for column, (label, text) in zip(example_columns, EXAMPLE_QUESTIONS):
                    with column:
                        st.button(
                            label,
                            key=f"example_{label.lower().replace(' ', '_')}",
                            on_click=_set_question,
                            args=(text,),
                            help=text,
                            use_container_width=True,
                        )

            action_columns = st.columns([2, 1])
            generate = action_columns[0].button(
                "Generate SQL",
                type="primary",
                disabled=model is None or not question.strip(),
                use_container_width=True,
            )
            action_columns[1].button(
                "Clear",
                use_container_width=True,
                on_click=_clear,
                help="Clear the question and result",
            )

        auto_generate = st.session_state.pop("auto_generate", False)
        clarification_selection = st.session_state.pop("clarification_selection", None)
        clarification_rule = st.session_state.pop("clarification_rule", None)
        if (generate or auto_generate) and question.strip() and model is not None:
            with st.spinner("Generating and validating SQL..."):
                result = ask(
                    question,
                    schema,
                    model=model,
                    config=_generation_config(),
                    auto_retry=True,
                    timeout_seconds=DEMO_TIMEOUT_SECONDS,
                    row_cap=DEMO_ROW_CAP,
                    rows_per_table=DEMO_ROWS_PER_TABLE,
                    metadata=active_metadata,
                    clarification_selection=clarification_selection,
                    clarification_rule=clarification_rule,
                )
            st.session_state["last_result"] = result

    _render_metadata_explorer(semantic_metadata, metadata_issues)

    result = st.session_state.get("last_result")
    if isinstance(result, AskResult):
        with st.container(key="result_card"):
            _render_result(result)
    elif not question.strip():
        st.markdown(
            '<div class="empty-hint">Type a question above, then click <b>Generate SQL</b>.</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="app-footer">Runs locally <span class="sep">·</span> '
        'SQL validated before execution <span class="sep">·</span> '
        "Read-only sandbox</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
