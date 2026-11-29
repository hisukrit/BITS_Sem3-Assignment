"""
Credit Default ML — Streamlit monitoring dashboard (DataOps).
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.config import (
    DEPLOYMENT_NAME,
    FIGURES_DIR,
    FLOW_NAME,
    LOGS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
)
from src.data.ingestion import BUSINESS_PROBLEM
from src.pipeline.run_log import read_run_logs

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Default ML",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#0f766e"
ACCENT_LIGHT = "#ccfbf1"
SURFACE = "#ffffff"
BORDER = "#d4d4d8"
TEXT = "#18181b"
MUTED = "#71717a"


def inject_theme() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&display=swap');

        html, body, [class*="css"] {{
            font-family: 'DM Sans', sans-serif;
        }}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] > div {{
            background: #fafafa;
            border-right: 1px solid {BORDER};
        }}
        section[data-testid="stSidebar"] [data-testid="stMarkdown"] h2 {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {TEXT};
            margin-bottom: 0.25rem;
        }}

        /* Branded header bar */
        .app-brand {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 1rem 1.25rem;
            margin: -1rem -1rem 1.25rem -1rem;
            background: {SURFACE};
            border-bottom: 1px solid {BORDER};
        }}
        .app-brand .mark {{
            width: 42px;
            height: 42px;
            border-radius: 10px;
            background: linear-gradient(145deg, #0f766e, #14b8a6);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.25rem;
        }}
        .app-brand h1 {{
            margin: 0;
            font-size: 1.35rem;
            font-weight: 700;
            color: {TEXT};
            line-height: 1.2;
        }}
        .app-brand p {{
            margin: 0.15rem 0 0 0;
            font-size: 0.82rem;
            color: {MUTED};
        }}

        /* Section title */
        .section-head {{
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {MUTED};
            margin: 0 0 0.5rem 0;
        }}

        /* Bordered Streamlit containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            border: 1px solid {BORDER} !important;
            border-radius: 12px !important;
            background: {SURFACE} !important;
            padding: 1rem 1.15rem !important;
            box-shadow: 0 1px 2px rgba(0,0,0,0.04);
        }}

        div[data-testid="stMetric"] {{
            background: #fafafa;
            border: 1px solid #e4e4e7;
            border-radius: 10px;
            padding: 0.75rem 1rem;
        }}
        [data-testid="stMetricLabel"] {{
            color: {MUTED} !important;
            font-size: 0.8rem !important;
        }}
        [data-testid="stMetricValue"] {{
            color: {ACCENT} !important;
            font-weight: 700 !important;
        }}

        /* Hide default streamlit header padding jump */
        header[data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="stImage"] {{
            background: #fafafa;
            padding: 0.75rem;
            border-radius: 10px;
            border: 1px solid {BORDER};
        }}
        [data-testid="stImage"] img {{
            width: 100% !important;
            height: auto !important;
            object-fit: contain;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=20)
def load_json(path: str) -> dict | None:
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def last_success(logs: list[dict]) -> dict | None:
    return next((r for r in reversed(logs) if r.get("status") == "success"), None)


def runs_table(logs: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "When (UTC)": (r.get("logged_at_utc") or "")[:19].replace("T", " "),
                "Status": (r.get("status") or "").upper(),
                "Sec": r.get("duration_seconds"),
                "Rows": (r.get("ingestion") or {}).get("row_count")
                or (r.get("preprocessing") or {}).get("processed_rows"),
            }
            for r in logs
        ]
    )


def top_series(data: dict | None, n: int = 10) -> pd.Series:
    if not data:
        return pd.Series(dtype=float)
    s = pd.Series(data, dtype=float).sort_values(key=abs, ascending=False)
    return s.head(n)


def horizontal_bar_chart(series: pd.Series, title: str, value_title: str) -> None:
    """Readable horizontal bars (Altair) for long feature names."""
    if series.empty:
        st.caption("No data")
        return
    frame = series.reset_index()
    frame.columns = ["feature", "value"]
    chart = (
        alt.Chart(frame)
        .mark_bar(color=ACCENT, cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X("value:Q", title=value_title),
            tooltip=["feature", alt.Tooltip("value", format=".4f")],
        )
        .properties(title=title, height=max(280, 22 * len(frame)))
    )
    st.altair_chart(chart, use_container_width=True)


def show_figure(path: Path, caption: str = "") -> None:
    if path.is_file():
        st.image(str(path), use_container_width=True)
        if caption:
            st.caption(caption)
    else:
        st.info("Chart not found — run the pipeline to regenerate figures.")


def card(border: bool = True):
    """Section wrapper with optional Streamlit border."""
    return st.container(border=border)


def section_label(text: str) -> None:
    st.markdown(f'<p class="section-head">{text}</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
inject_theme()

logs = read_run_logs(100)
prep = load_json(str(REPORTS_DIR / "preprocessing_report.json"))
eda = load_json(str(REPORTS_DIR / "eda_report.json"))
ok = last_success(logs)

n_ok = sum(1 for r in logs if r.get("status") == "success")
n_fail = sum(1 for r in logs if r.get("status") == "failed")
rate = (100.0 * n_ok / len(logs)) if logs else 0.0

row_count = (ok or {}).get("ingestion", {}).get("row_count")
if row_count is None and prep:
    row_count = prep.get("processed_rows")
pq = PROCESSED_DIR / "processed.parquet"
if row_count is None and pq.exists():
    row_count = len(pd.read_parquet(pq))

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Credit Default ML")
    st.caption("Pipeline monitor")

    page = st.radio(
        "Navigate",
        [
            "Home",
            "Pipeline runs",
            "Preprocessing",
            "EDA",
            "Charts",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    if st.button("Refresh", use_container_width=True, type="primary"):
        st.cache_data.clear()
        st.rerun()

    with st.container(border=True):
        section_label("Orchestration")
        st.code(FLOW_NAME, language=None)
        st.caption(DEPLOYMENT_NAME)
        st.markdown("[Prefect](http://127.0.0.1:4200) · [API](http://127.0.0.1:8000/docs)")

    with st.container(border=True):
        section_label("Health")
        st.metric("Success", f"{rate:.0f}%")
        st.caption(f"{n_ok} passed · {n_fail} failed")

# ---------------------------------------------------------------------------
# Main — brand row
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-brand">
        <div class="mark">💳</div>
        <div>
            <h1>Credit default data pipeline</h1>
            <p>Ingestion → preprocessing → EDA · 30k records · OpenML / UCI</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
if page == "Home":
    # —— Live KPIs ——
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Runs", len(logs))
    c2.metric("Success rate", f"{rate:.0f}%")
    c3.metric("Rows", f"{row_count:,}" if row_count else "—")
    c4.metric(
        "Last duration",
        f"{ok.get('duration_seconds', 0):.2f}s" if ok else "—",
    )

    st.write("")

    with card():
        st.subheader("About this project")
        st.markdown(
            """
            **Cloud-based data science application** for BITS — combines an automated **data
            pipeline** (ingestion, preprocessing, EDA, DataOps) with **REST API** access to
            application and run metadata.

            **Goal:** predict whether a credit-card client will **default on payment next month**,
            using a public dataset of ~**30,000** clients and **23** payment/demographic features.
            Outputs support risk scoring, reporting, and monitored batch analytics.
            """
        )

    arch_l, arch_r = st.columns([1.15, 1], gap="large")

    with arch_l:
        with card():
            st.subheader("Architecture")
            st.markdown(
                f"""
                ```mermaid
                flowchart LR
                    subgraph sources [Sources]
                        DS[(OpenML / UCI\\nCredit Default)]
                    end
                    subgraph pipeline [Data pipeline]
                        ING[Ingestion]
                        PRE[Preprocessing]
                        EDA[EDA]
                    end
                    subgraph ops [DataOps]
                        PF[Prefect flow\\n{DEPLOYMENT_NAME}]
                        LOG[(Run logs)]
                    end
                    subgraph consumers [Consumers]
                        ST[Streamlit dashboard]
                        API[FastAPI]
                        ART[(artifacts/)]
                    end
                    DS --> ING --> PRE --> EDA --> ART
                    PF -. schedule 2 min .-> ING
                    PF --> LOG --> ST
                    API --> ART
                    API --> PF
                ```
                """
            )
            st.caption("Orchestration UI: Prefect Server/Cloud · Scheduled every **2 minutes** (DataOps).")

    with arch_r:
        with card():
            st.subheader("Pipeline stages")
            stages = pd.DataFrame(
                [
                    {
                        "Stage": "1 · Business",
                        "Module": "ingestion.py",
                        "Output": "Business context + raw DataFrame",
                    },
                    {
                        "Stage": "2 · Ingestion",
                        "Module": "ingestion.py",
                        "Output": "data/raw/*.csv",
                    },
                    {
                        "Stage": "3 · Preprocess",
                        "Module": "preprocessing.py",
                        "Output": "Stats, impute, MinMax, parquet",
                    },
                    {
                        "Stage": "4 · EDA",
                        "Module": "eda.py",
                        "Output": "Correlations, RF importance, PNGs",
                    },
                    {
                        "Stage": "5 · DataOps",
                        "Module": "pipeline/flow.py",
                        "Output": "Prefect runs + JSONL logs",
                    },
                    {
                        "Stage": "6 · API",
                        "Module": "api/main.py",
                        "Output": "Health, reports, Prefect proxy",
                    },
                ]
            )
            st.dataframe(stages, use_container_width=True, hide_index=True)

        with card():
            section_label("Tech stack")
            t1, t2 = st.columns(2)
            with t1:
                st.markdown(
                    """
                    - **Python** 3.9+
                    - **pandas** / **scikit-learn**
                    - **matplotlib** / **seaborn**
                    - **Prefect** 2.x (workflows)
                    """
                )
            with t2:
                st.markdown(
                    """
                    - **FastAPI** + **Uvicorn**
                    - **Streamlit** (this UI)
                    - **OpenML** → UCI dataset 42477
                    - **pytest** (API tests)
                    """
                )

    left, right = st.columns(2, gap="large")

    with left:
        with card():
            st.subheader("Business problem")
            st.write(BUSINESS_PROBLEM)

            st.divider()
            section_label("Dataset")
            st.markdown(
                """
                | Field | Detail |
                |-------|--------|
                | Name | Default of Credit Card Clients (Taiwan) |
                | Records | 30,000 |
                | Features | 23 numeric/categorical + target |
                | Target | `default` (0/1 next-month default) |
                """
            )
            if ok and ok.get("ingestion"):
                st.caption(ok["ingestion"].get("source", ""))
            raw = RAW_DIR / "credit_card_default_openml.csv"
            if raw.exists():
                st.caption(f"Local path: `{raw}`")

        with card():
            st.subheader("API surface (Sub-objective 2)")
            st.markdown(
                """
                | Endpoint | Purpose |
                |----------|---------|
                | `GET /health` | Liveness |
                | `GET /api/v1/application` | Flow, deployment, paths |
                | `GET /api/v1/pipeline/runs` | Local run log |
                | `GET /api/v1/reports/eda` | Latest EDA JSON |
                | `GET /api/v1/prefect/flows` | Prefect orchestration API |
                """
            )
            st.link_button("Open API docs", "http://127.0.0.1:8000/docs", use_container_width=True)

    with right:
        with card():
            st.subheader("Last successful run")
            if ok:
                st.success(f"Completed in **{ok.get('duration_seconds')}s**")
                eda_meta = ok.get("eda") or {}
                a, b = st.columns(2)
                a.metric("Missing values", prep.get("missing_total", 0) if prep else 0)
                b.metric("Charts", len((eda_meta.get("figures") or {})))
                st.caption(f"Run ID: `{ok.get('run_id', '')[:8]}…`")
            else:
                st.warning("Run `python -m src.pipeline.flow` once to populate artifacts.")

        with card():
            st.subheader("Repository layout")
            st.markdown(
                """
                ```
                API/
                ├── src/data/          # ingest, preprocess, EDA
                ├── src/pipeline/      # Prefect flow + logs
                ├── api/               # FastAPI app
                ├── dashboard/         # Streamlit (you are here)
                ├── artifacts/         # reports, figures, logs
                ├── scripts/           # deploy + scheduler
                └── tests/             # API & preprocessing tests
                ```
                """
            )

        with card():
            st.subheader("How to run locally")
            st.code(
                "export PYTHONPATH=.\n"
                "python -m src.pipeline.flow\n"
                "uvicorn api.main:app --port 8000\n"
                "streamlit run dashboard/app.py",
                language="bash",
            )
            st.caption(f"Prefect flow name: `{FLOW_NAME}`")

elif page == "Pipeline runs":
    with card():
        st.subheader("Execution history")
        if not logs:
            st.info("No runs in the log yet.")
        else:
            st.dataframe(
                runs_table(logs),
                use_container_width=True,
                hide_index=True,
                column_config={"Sec": st.column_config.NumberColumn(format="%.2f")},
            )

    failures = [r for r in logs if r.get("status") == "failed"]
    if failures:
        with card():
            section_label("Latest error")
            last_f = failures[-1]
            st.error(last_f.get("error", "Unknown error"))
            st.caption(last_f.get("logged_at_utc", "")[:19].replace("T", " ") + " UTC")

    if ok:
        with st.expander("Latest success payload"):
            st.json(ok)

elif page == "Preprocessing":
    if not prep:
        with card():
            st.warning("No preprocessing report. Run the pipeline first.")
    else:
        m1, m2, m3 = st.columns(3)
        norm = prep.get("normalization") or {}
        m1.metric("Rows", prep.get("processed_rows", "—"))
        m2.metric("Features scaled", len(norm.get("columns") or []))
        m3.metric("Imputed (numeric)", len(prep.get("numeric_imputation_median") or {}))

        st.write("")
        with card():
            st.subheader("Missing values")
            miss = pd.Series(prep.get("missing_counts") or {})
            miss = miss[miss > 0].sort_values(ascending=False)
            if len(miss):
                horizontal_bar_chart(miss.sort_values(ascending=True), "Missing by column", "Count")
            else:
                st.success("No missing values reported.")

        d1, d2 = st.columns(2, gap="medium")
        with d1:
            with card():
                st.subheader("Column types")
                st.dataframe(
                    pd.DataFrame(
                        [{"Column": k, "Dtype": v} for k, v in (prep.get("dtypes") or {}).items()]
                    ),
                    use_container_width=True,
                    hide_index=True,
                    height=320,
                )
        with d2:
            with card():
                st.subheader("Normalization")
                st.write(f"**Method:** {norm.get('method', '—')}")
                st.write(f"**Range:** {norm.get('feature_range', '—')}")
                st.caption(f"{len(norm.get('columns') or [])} numeric columns scaled")

        if pq.exists():
            with card():
                st.subheader("Processed sample")
                st.dataframe(pd.read_parquet(pq).head(8), use_container_width=True)

elif page == "EDA":
    if not eda:
        with card():
            st.warning("No EDA report. Run the pipeline first.")
    else:
        corr = top_series(eda.get("feature_target_correlation"))
        imp = top_series(eda.get("feature_importance_top15"))

        with card():
            horizontal_bar_chart(corr.sort_values(ascending=True), "Correlation with default", "Pearson r")

        with card():
            horizontal_bar_chart(imp.sort_values(ascending=True), "Feature importance", "Score")

        with card():
            st.subheader("Insights")
            if corr is not None and len(corr):
                top = corr.index[0]
                st.markdown(
                    f"- Strongest linear signal: **{top}** (r = {corr.iloc[0]:.3f})"
                )
            if imp is not None and len(imp):
                st.markdown(f"- Top model driver: **{imp.index[0]}** (imp = {imp.iloc[0]:.4f})")
            if eda.get("binning"):
                st.markdown(f"- Binning applied on **{eda['binning'].get('column', '?')}**")

        with st.expander("Full EDA JSON"):
            st.json(eda)

elif page == "Charts":
    st.caption("Figures are full-width for readability. Re-run `python -m src.pipeline.flow` after code updates.")

    chart_sets = [
        (
            "Target distribution",
            FIGURES_DIR / "target_distribution.png",
            "Class balance: non-default vs default",
        ),
        (
            "Feature distribution",
            FIGURES_DIR / "univariate_feature.png",
            "Example normalized numeric feature",
        ),
        (
            "Correlations",
            FIGURES_DIR / "correlation_with_target.png",
            "Strength of linear relationship with default",
        ),
        (
            "Feature importance",
            FIGURES_DIR / "feature_importance.png",
            "Random Forest impurity-based importance",
        ),
        (
            "Correlation matrix",
            FIGURES_DIR / "bivariate_correlation.png",
            "Pearson correlations between top features",
        ),
    ]

    for title, path, caption in chart_sets:
        with card():
            st.subheader(title)
            show_figure(path, caption)

    legacy = FIGURES_DIR / "univariate_eda.png"
    if legacy.is_file():
        with st.expander("Legacy combined univariate figure"):
            show_figure(legacy, "Older side-by-side export")