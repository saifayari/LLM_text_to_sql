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
from app_core.service import AskResult, ask, default_gguf_path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_CTX = int(os.environ.get("N_CTX", "2048"))
N_THREADS = int(os.environ["N_THREADS"]) if os.environ.get("N_THREADS") else None
N_GPU_LAYERS = int(os.environ.get("N_GPU_LAYERS", "0"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "256"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))
MODEL_FILE = os.environ.get("MODEL_FILE", "qwen2.5-coder-1.5b-sql-q4_k_m.gguf")
MODEL_REPO = os.environ.get("MODEL_REPO", "").strip()
MODEL_CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", str(ROOT / ".cache" / "models")))

DEFAULT_SCHEMA = """CREATE TABLE departments (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE employees (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    department_id INTEGER REFERENCES departments(id),
    salary REAL,
    hired_on DATE
);"""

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


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

CSS = """
<style>
  #MainMenu {visibility: hidden;}
  footer {visibility: hidden;}
  div[data-testid="stToolbar"] {visibility: hidden; height: 0;}
  div[data-testid="stAppDeployButton"] {display: none !important;}
  header[data-testid="stHeader"] {background: transparent;}
  .block-container {max-width: 980px; padding-top: 2rem; padding-bottom: 2.5rem;}
  .hero h1 {margin: 0 0 0.4rem 0; font-size: 2.2rem; line-height: 1.15; color: #0f172a;}
  .hero p {margin: 0 0 0.4rem 0; max-width: 46rem; color: #475569; font-size: 1rem;}
  .stTextArea textarea {font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;}
  div[data-testid="stMetric"] {background: #f8fafc; border: 1px solid #e2e8f0;
      border-radius: 12px; padding: 0.55rem 0.8rem;}
  @media (max-width: 768px) {
      .block-container {padding-left: 0.6rem; padding-right: 0.6rem;}
      .hero h1 {font-size: 1.7rem;}
  }
</style>
"""


def _render_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Text to SQL</h1>
          <p>Ask a question about your data in plain English. The generated
          query is validated, then run on a read-only in-memory sandbox.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Result rendering
# ---------------------------------------------------------------------------


def _clear() -> None:
    st.session_state.pop("last_result", None)
    st.session_state["question"] = ""


def _render_result(result: AskResult) -> None:
    if result.error and (result.verdict is None or result.verdict.ok):
        st.error(result.error)

    if result.sql:
        st.markdown("#### SQL query")
        st.code(result.sql, language="sql")

    verdict = result.verdict
    if verdict is not None:
        if verdict.ok:
            st.success("The query is safe and matches the schema.")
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
        st.markdown("#### Result")
        if frame.empty:
            st.info("The query ran successfully and returned no rows.")
        else:
            st.dataframe(frame, hide_index=True, use_container_width=True)
            st.download_button(
                "Download CSV",
                frame.to_csv(index=False).encode("utf-8"),
                file_name="query_result.csv",
                mime="text/csv",
                key="download_result",
            )
        caption = f"{execution.row_count} row(s)"
        if execution.truncated:
            caption += f" · truncated at {execution.row_cap}"
        st.caption(caption)
    elif result.ok is False and verdict is not None and verdict.ok:
        st.info("The query is valid, but it did not execute. See the error above.")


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

    _render_header()

    if model_error:
        st.warning("The SQL model is not available right now. Please try again later.")

    with st.expander("Database schema", expanded=True):
        schema = st.text_area(
            "Schema (CREATE TABLE statements)",
            value=DEFAULT_SCHEMA,
            height=220,
            key="schema",
            help="Only tables and columns in this schema can be queried.",
            label_visibility="collapsed",
        )

    question = st.text_area(
        "Question",
        key="question",
        height=100,
        placeholder="e.g. Which department has the highest average salary?",
    )

    action_columns = st.columns([1.4, 1, 3])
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
    )

    if generate and question.strip():
        with st.spinner("Generating and validating SQL..."):
            result = ask(
                question,
                schema,
                model=model,
                config=_generation_config(),
                auto_retry=True,
                timeout_seconds=2.0,
                row_cap=100,
            )
        st.session_state["last_result"] = result

    result = st.session_state.get("last_result")
    if isinstance(result, AskResult):
        st.divider()
        _render_result(result)
    elif not question.strip():
        st.info("Type a question above, then click **Generate SQL**.")


if __name__ == "__main__":
    main()
