"""Text2SQL Studio — local GGUF, guardrailed SQLite, no external API.

Run with the application environment::

    .\\.venv-app\\Scripts\\python.exe -m streamlit run app/streamlit_app.py

The model is the merged QLoRA adapter converted to GGUF Q4_K_M.  Inference,
validation and execution live in ``app_core``; this file is presentation only.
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

from app_core.demo import DEMO_CASES, DemoCase, inspect_schema
from app_core.guardrails import UNANSWERABLE
from app_core.inference import GenerationConfig, load_model
from app_core.prompts import PromptMode
from app_core.service import AskResult, ask, default_gguf_path, fix_sql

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
RESULTS_DIR = ROOT / "results"

MODE_LABELS: dict[str, str] = {
    "finetuned": "Fine-tuned (recommended)",
    "zero_shot": "Zero-shot",
    "few_shot": "Few-shot",
    "cot": "Chain-of-thought",
}
LABEL_TO_MODE = {label: mode for mode, label in MODE_LABELS.items()}

CUSTOM_SCHEMA_EXAMPLE = """CREATE TABLE notes (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT,
    created_on DATE
);
CREATE TABLE tags (
    id INTEGER PRIMARY KEY,
    note_id INTEGER REFERENCES notes(id),
    name TEXT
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

    raise FileNotFoundError(
        f"No local GGUF found at {local}. Set MODEL_PATH to a .gguf file, "
        "or set MODEL_REPO/MODEL_FILE for a Hugging Face download. "
        "See train/gguf_conversion_log.md for the conversion commands."
    )


def _model_info(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    name = path.name.lower()
    if "q4_k_m" in name:
        quantization = "Q4_K_M"
    elif "f16" in name or "fp16" in name:
        quantization = "FP16"
    else:
        quantization = "GGUF"
    return {
        "name": path.name,
        "path": str(path),
        "quantization": quantization,
        "size_gb": size / (1024**3),
        "n_ctx": N_CTX,
        "n_threads": N_THREADS if N_THREADS is not None else "auto",
        "n_gpu_layers": N_GPU_LAYERS,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
    }


@st.cache_resource(show_spinner="Loading local GGUF model...")
def _load_cached_model() -> tuple[Any, dict[str, Any]]:
    path = _resolve_model_path()
    model = load_model(
        path,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        n_gpu_layers=N_GPU_LAYERS,
        verbose=False,
    )
    return model, _model_info(path)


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
  .block-container {max-width: 1180px; padding-top: 1.2rem; padding-bottom: 2.5rem;}
  .hero {
      padding: 1.15rem 1.35rem 1.2rem 1.35rem;
      border: 1px solid #e2e8f0;
      border-radius: 18px;
      background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
      margin-bottom: 1rem;
  }
  .hero .kicker {
      font-size: 0.72rem; letter-spacing: 0.14em; font-weight: 700;
      color: #4f46e5; text-transform: uppercase;
  }
  .hero h1 {margin: 0.25rem 0 0.35rem 0; font-size: 2.15rem; line-height: 1.15; color: #0f172a;}
  .hero p {margin: 0; max-width: 62rem; color: #475569; font-size: 0.98rem;}
  .pill {
      display: inline-block; padding: 0.18rem 0.62rem; margin: 0.55rem 0.35rem 0 0;
      border-radius: 999px; background: #e0e7ff; color: #3730a3;
      font-size: 0.74rem; font-weight: 650; letter-spacing: 0.01em;
  }
  .pill.green {background: #dcfce7; color: #166534;}
  .pill.gray {background: #e2e8f0; color: #334155;}
  .stTextArea textarea {font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;}
  div[data-testid="stSidebar"] {border-right: 1px solid rgba(148, 163, 184, 0.28);}
  div[data-testid="stMetric"] {background: #f8fafc; border: 1px solid #e2e8f0;
      border-radius: 12px; padding: 0.55rem 0.8rem;}
  @media (max-width: 768px) {
      .block-container {padding-left: 0.6rem; padding-right: 0.6rem;}
      .hero h1 {font-size: 1.65rem;}
  }
</style>
"""


def _render_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="kicker">Local Text-to-SQL · University Demo</div>
          <h1>Text2SQL Studio</h1>
          <p>Ask a business question in plain English. A local Qwen2.5-Coder model
          writes SQLite SQL, the guardrails validate it, and a read-only sandbox
          runs it. No external API, no data leaves this machine.</p>
          <div>
            <span class="pill green">Local GGUF</span>
            <span class="pill">Q4_K_M · CPU</span>
            <span class="pill">Guardrailed SELECT only</span>
            <span class="pill gray">No external API</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def _render_model_card(info: dict[str, Any] | None, error: str | None) -> None:
    st.sidebar.markdown("### Model")
    if info:
        st.sidebar.markdown(f"**{info['name']}**")
        st.sidebar.caption(
            f"{info['quantization']} · {info['size_gb']:.2f} GB · "
            f"{'CPU' if info['n_gpu_layers'] == 0 else 'GPU'} · local"
        )
        st.sidebar.caption(
            f"n_ctx={info['n_ctx']} · threads={info['n_threads']} · "
            f"max_tokens={info['max_tokens']} · temp={info['temperature']}"
        )
    else:
        st.sidebar.error("Model not loaded")
        if error:
            st.sidebar.caption(error)
        with st.sidebar.expander("How to load the model"):
            st.code(
                '$env:MODEL_PATH = "C:\\path\\to\\qwen2.5-coder-1.5b-sql-q4_k_m.gguf"\n'
                ".\\\\.venv-app\\\\Scripts\\\\python.exe -m streamlit run app/streamlit_app.py",
                language="powershell",
            )


def _render_result(result: AskResult, *, download_key: str) -> None:
    """Render one service result consistently in Ask and Debug tabs."""
    if result.error and (result.verdict is None or result.verdict.ok):
        st.error(result.error)

    if result.sql:
        st.markdown("#### Generated SQL")
        st.code(result.sql, language="sql")

    verdict = result.verdict
    if verdict is not None:
        if verdict.ok:
            st.success("Guardrails passed: one safe SELECT, identifiers match the schema.")
        elif verdict.reason == UNANSWERABLE:
            st.warning(
                "The model marked this question as UNANSWERABLE: it could not be "
                "answered from the selected schema."
            )
        else:
            st.error(f"Guardrails rejected the query: {verdict.reason}")
            if verdict.hallucinated_identifiers:
                names = ", ".join(f"`{name}`" for name in verdict.hallucinated_identifiers)
                st.markdown(f"Unknown identifiers not in the schema: {names}")

    if result.execution is not None:
        execution = result.execution
        frame = pd.DataFrame(execution.rows, columns=execution.columns)
        st.markdown("#### Result")
        if frame.empty:
            st.info("The query ran successfully and returned no rows.")
        else:
            st.dataframe(frame, hide_index=True, use_container_width=True)
        caption = f"{execution.row_count} row(s) returned"
        if execution.truncated:
            caption += f" · truncated at the {execution.row_cap}-row cap"
        caption += f" · timeout {execution.timeout_seconds:g}s · read-only sandbox"
        st.caption(caption)
        if not frame.empty:
            st.download_button(
                "Download CSV",
                frame.to_csv(index=False).encode("utf-8"),
                file_name="query_result.csv",
                mime="text/csv",
                key=download_key,
            )
    elif result.ok is False and verdict is not None and verdict.ok:
        st.info("The SQL is valid, but it did not execute. See the error above.")

    columns = st.columns(3)
    columns[0].metric("Latency", f"{result.latency_ms:,.0f} ms")
    columns[1].metric("Attempts", result.attempts or "—")
    rows = result.execution.row_count if result.execution is not None else "—"
    columns[2].metric("Rows", rows)

    if result.history:
        with st.expander("Attempt history"):
            st.dataframe(
                pd.DataFrame([attempt.to_dict() for attempt in result.history]),
                hide_index=True,
                use_container_width=True,
            )

    if verdict is not None and verdict.normalized_sql and verdict.normalized_sql != result.sql:
        with st.expander("Normalized SQL used for execution"):
            st.code(verdict.normalized_sql, language="sql")


def _set_question(value: str) -> None:
    st.session_state["ask_question"] = value


def _reset_ask_state() -> None:
    st.session_state["ask_question"] = ""
    st.session_state.pop("last_result", None)


def _case_for_label(label: str) -> DemoCase | None:
    for case in DEMO_CASES:
        if case.label == label:
            return case
    return None


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------


def _render_ask_tab(
    model: Any | None,
    mode: PromptMode,
    auto_retry: bool,
    row_cap: int,
    timeout_seconds: float,
) -> None:
    st.subheader("Ask the database")
    st.caption(
        "Choose a demo database or paste your own DDL, then ask a question. "
        "The model output is untrusted until the guardrails approve it."
    )

    labels = [case.label for case in DEMO_CASES] + ["Custom schema"]
    choice = st.selectbox(
        "Demo database",
        labels,
        key="ask_case",
        on_change=_reset_ask_state,
    )
    case = _case_for_label(choice)

    if case is not None:
        schema = case.schema
        st.caption(case.description)
        with st.expander("View schema DDL"):
            st.code(schema, language="sql")
    else:
        schema = st.text_area(
            "Schema (CREATE TABLE statements)",
            value=CUSTOM_SCHEMA_EXAMPLE,
            height=230,
            key="custom_schema",
            help="Only tables and columns in this DDL can be queried.",
        )

    st.markdown("**Try an example**")
    if case is not None:
        example_columns = st.columns(len(case.examples))
        for column, example in zip(example_columns, case.examples):
            column.button(
                example.question,
                key=f"example_{case.key}_{example.question}",
                on_click=_set_question,
                args=(example.question,),
                use_container_width=True,
            )
    else:
        st.caption("Custom schemas have no canned examples. Ask anything about the tables above.")

    question = st.text_area(
        "Question",
        key="ask_question",
        height=96,
        placeholder="e.g. Which department has the highest average salary?",
    )

    action_columns = st.columns([1.6, 1, 2.4])
    generate = action_columns[0].button(
        "Generate SQL",
        type="primary",
        disabled=model is None,
        use_container_width=True,
    )
    action_columns[1].button(
        "Clear",
        on_click=_reset_ask_state,
        use_container_width=True,
    )

    if generate:
        hint_sql = case.hint_for(question) if case is not None else None
        with st.spinner("Generating, validating and executing locally..."):
            result = ask(
                question,
                schema,
                model=model,
                mode=mode,
                config=_generation_config(),
                auto_retry=auto_retry,
                timeout_seconds=timeout_seconds,
                row_cap=row_cap,
                hint_sql=hint_sql,
            )
        st.session_state["last_result"] = result

    result = st.session_state.get("last_result")
    if isinstance(result, AskResult):
        st.divider()
        st.caption(f"Mode: `{result.mode}`")
        _render_result(result, download_key="download_ask")
    else:
        st.info(
            "Pick an example question or type your own, then click **Generate SQL**. "
            "Nothing is executed until the guardrails accept the query."
        )


def _render_schema_tab() -> None:
    st.subheader("Schema explorer")
    st.caption(
        "Inspect the tables the model can see. Demo rows are generated "
        "deterministically in memory; no database file is written."
    )

    labels = [case.label for case in DEMO_CASES] + ["Custom schema"]
    choice = st.selectbox("Database", labels, key="schema_case")
    case = _case_for_label(choice)

    if case is not None:
        schema = case.schema
        hint_sql = case.examples[0].hint_sql
        st.caption(case.description)
    else:
        schema = st.text_area(
            "Schema (CREATE TABLE statements)",
            value=CUSTOM_SCHEMA_EXAMPLE,
            height=220,
            key="schema_custom",
        )
        hint_sql = None

    if not schema.strip():
        st.warning("Paste a schema to inspect it.")
        return

    try:
        info = inspect_schema(schema, hint_sql=hint_sql, rows_per_table=6, sample_limit=5)
    except Exception as exc:  # FakeDBError / parse errors
        st.error(f"Could not inspect this schema: {exc}")
        return

    summary = st.columns(3)
    summary[0].metric("Tables", info.table_count)
    summary[1].metric("Columns", info.column_count)
    summary[2].metric("Demo rows", info.row_count)

    for table in info.tables:
        with st.container(border=True):
            st.markdown(f"#### `{table.name}`")
            st.caption(f"{table.column_count} columns · {table.row_count} rows")
            column_frame = pd.DataFrame(
                [
                    {
                        "Column": column.name,
                        "Type": column.type_name,
                        "Nullable": "yes" if column.nullable else "no",
                        "Primary key": "yes" if column.primary_key else "",
                        "References": column.references or "",
                    }
                    for column in table.columns
                ]
            )
            st.dataframe(column_frame, hide_index=True, use_container_width=True)
            if table.sample_rows:
                st.markdown("**Sample rows**")
                st.dataframe(
                    pd.DataFrame(table.sample_rows, columns=list(table.sample_columns)),
                    hide_index=True,
                    use_container_width=True,
                )
            with st.expander("DDL"):
                st.code(table.create_sql, language="sql")

    with st.expander("Full schema DDL"):
        st.code(info.ddl, language="sql")


def _render_debug_tab(
    model: Any | None,
    row_cap: int,
    timeout_seconds: float,
) -> None:
    st.subheader("Debug SQL")
    st.caption(
        "Paste a broken query, its schema and the SQLite error. The local model "
        "returns one corrected SELECT, which is validated and executed normally."
    )

    default_schema = DEMO_CASES[0].schema
    schema = st.text_area("Schema", value=default_schema, height=200, key="debug_schema")
    broken = st.text_area(
        "Broken query",
        value="SELECT name FROM employees WHERE dept_name = 'Sales';",
        height=110,
        key="debug_broken",
    )
    error_message = st.text_area(
        "SQLite error message",
        value="no such column: dept_name",
        height=90,
        key="debug_error",
    )

    if st.button("Repair query", type="primary", disabled=model is None):
        hint_sql = (
            DEMO_CASES[0].examples[0].hint_sql
            if schema.strip() == DEMO_CASES[0].schema.strip()
            else None
        )
        with st.spinner("Repairing locally..."):
            result = fix_sql(
                schema,
                broken,
                error_message,
                model=model,
                config=_generation_config(),
                timeout_seconds=timeout_seconds,
                row_cap=row_cap,
                hint_sql=hint_sql,
            )
        st.session_state["debug_result"] = result

    result = st.session_state.get("debug_result")
    if isinstance(result, AskResult):
        st.divider()
        _render_result(result, download_key="download_debug")


def _render_metrics_tab() -> None:
    st.subheader("Evaluation metrics")
    st.caption(
        "Recorded results only. Nothing is recomputed or invented here."
    )

    summary_path = RESULTS_DIR / "summary.csv"
    if summary_path.exists():
        try:
            frame = pd.read_csv(summary_path)
            st.dataframe(frame, hide_index=True, use_container_width=True)
            st.caption(f"Source: `{summary_path}`")
        except Exception as exc:
            st.error(f"Could not read summary.csv: {exc}")
    else:
        st.info(
            "No `results/summary.csv` yet. Run the evaluation with `.venv-train`, "
            "then restart the app."
        )

    charts_dir = RESULTS_DIR / "charts"
    images = sorted(charts_dir.glob("*.png")) if charts_dir.exists() else []
    if images:
        st.markdown("### Charts")
        columns = st.columns(2)
        for index, image in enumerate(images):
            columns[index % 2].image(str(image), caption=image.name, use_container_width=True)

    comparison = RESULTS_DIR / "gguf_comparison.md"
    if comparison.exists():
        with st.expander("FP16 vs GGUF Q4_K_M comparison"):
            st.markdown(comparison.read_text(encoding="utf-8"))

    benchmark = RESULTS_DIR / "quantization_benchmark.md"
    if benchmark.exists():
        with st.expander("Same-CPU quantization benchmark"):
            st.markdown(benchmark.read_text(encoding="utf-8"))

    eval_md = RESULTS_DIR / "eval_summary.md"
    if eval_md.exists():
        with st.expander("Evaluation summary"):
            st.markdown(eval_md.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Text2SQL Studio",
        page_icon="🗄️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    model: Any | None = None
    model_info: dict[str, Any] | None = None
    model_error: str | None = None
    try:
        model, model_info = _load_cached_model()
    except Exception as exc:  # surfaced, never hidden
        model_error = str(exc)

    with st.sidebar:
        st.markdown("## Text2SQL Studio")
        st.caption("Local model · guardrailed SQLite · no external API")
        st.divider()
        _render_model_card(model_info, model_error)
        if st.button("Reload model", use_container_width=True):
            _load_cached_model.clear()
            st.rerun()

        st.divider()
        st.markdown("### Generation")
        mode_label = st.selectbox(
            "Prompt mode",
            list(MODE_LABELS.values()),
            index=0,
            help="The model was fine-tuned with the 'Fine-tuned' prompt. "
            "The other modes are prompt-engineering ablations.",
        )
        mode = LABEL_TO_MODE[mode_label]
        auto_retry = st.toggle(
            "Auto-retry on error",
            value=True,
            help="Feed guardrail or SQLite errors back to the model (max 2 retries).",
        )
        with st.expander("Advanced"):
            row_cap = st.number_input("Row cap", min_value=10, max_value=500, value=100, step=10)
            timeout_seconds = st.slider(
                "Sandbox timeout (s)", min_value=0.5, max_value=5.0, value=2.0, step=0.5
            )

        st.divider()
        st.caption(
            "Demo rows are synthetic and generated in memory. "
            "The merged fp16 model, adapter and evaluation artifacts are untouched."
        )

    _render_header()

    if model_error:
        st.warning(
            "The model is not loaded, so generation is disabled. "
            "The schema explorer and metrics remain available."
        )
        with st.expander("Model setup", expanded=False):
            st.code(
                '$env:MODEL_PATH = "C:\\path\\to\\qwen2.5-coder-1.5b-sql-q4_k_m.gguf"\n'
                ".\\\\.venv-app\\\\Scripts\\\\python.exe -m streamlit run app/streamlit_app.py",
                language="powershell",
            )
            st.caption(model_error)

    ask_tab, schema_tab, debug_tab, metrics_tab = st.tabs(
        ["Ask", "Schema explorer", "Debug SQL", "Metrics"]
    )
    with ask_tab:
        _render_ask_tab(model, mode, auto_retry, int(row_cap), float(timeout_seconds))
    with schema_tab:
        _render_schema_tab()
    with debug_tab:
        _render_debug_tab(model, int(row_cap), float(timeout_seconds))
    with metrics_tab:
        _render_metrics_tab()

    st.divider()
    st.caption(
        "Local-only Text2SQL demo · Qwen2.5-Coder-1.5B + QLoRA · GGUF Q4_K_M · "
        "SELECT-only sandbox · no external API."
    )


if __name__ == "__main__":
    main()
