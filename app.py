"""SIFI Calculator | Applied Math & Engineering Suite.

Beginner-friendly, zero-typing-by-default Streamlit dashboard featuring a
high-contrast Light/Dark theme toggle, interactive App Map, live LaTeX
equation previews, Academic Math Mode, and Real-World Industry Mode.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import sympy as sp

from solvers import (
    analyze_statistics,
    convert_base,
    run_pca,
    simulate_battery_cooling,
    simulate_resonance,
    solve_complex,
    solve_dc_power_grid,
    solve_eigen,
    solve_first_order_ode,
    solve_higher_order_ode,
    solve_implied_vol,
    solve_inequality,
    solve_irr,
    solve_iterative_system,
    solve_root,
    solve_vectors,
)
from solvers.root_finding import _parse_single_var_expr

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SIFI Calculator | Applied Math & Engineering Suite",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Modern App UI & High-Contrast Light/Dark Theme CSS
# ---------------------------------------------------------------------------
def _inject_theme_css(is_dark: bool = False) -> None:
    """Inject a clean, high-contrast Light Slate & Royal Blue theme."""
    st.markdown(
        """
        <style>
            :root, .stApp {
                color-scheme: light !important;
                --primary-color: #1D4ED8 !important;
                --background-color: #F8FAFC !important;
                --secondary-background-color: #FFFFFF !important;
                --text-color: #0F172A !important;
                --font: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            }
            .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stMain"] {
                background-color: #F8FAFC !important;
                color: #0F172A !important;
            }
            [data-testid="stSidebar"], [data-testid="stSidebar"] > div, [data-testid="stSidebarContent"] {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border-right: 1px solid #E2E8F0 !important;
            }
            .block-container {
                padding-top: 1.25rem;
                padding-bottom: 2.5rem;
                max-width: 1380px;
            }
            h1, h2, h3, h4, h5, h6, p, span, label, li, td, th, strong, em,
            .katex, .katex *,
            [data-testid="stMarkdownContainer"] *,
            [data-testid="stWidgetLabel"] *,
            .stRadio *, .stCheckbox *, .stSelectbox *, .stNumberInput *, .stSlider *, .stTextInput * {
                color: #0F172A !important;
            }
            .stCaption, small, [data-testid="stCaptionContainer"] * {
                color: #475569 !important;
            }
            code, pre {
                background-color: #EFF6FF !important;
                color: #1E3A8A !important;
                border: 1px solid #BFDBFE !important;
                padding: 0.12rem 0.4rem !important;
                border-radius: 6px !important;
            }
            .sifi-header {
                background: #FFFFFF !important;
                border: 1px solid #E2E8F0 !important;
                border-radius: 16px;
                padding: 1.15rem 1.4rem;
                margin-bottom: 1rem;
                box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
            }
            .sifi-badge {
                display: inline-block;
                font-size: 0.76rem;
                font-weight: 700;
                letter-spacing: 0.03em;
                color: #1D4ED8 !important;
                background-color: #EFF6FF !important;
                border: 1px solid #93C5FD !important;
                border-radius: 999px;
                padding: 0.18rem 0.72rem;
                margin-bottom: 0.45rem;
            }
            .sifi-guide-card {
                background-color: #FFFFFF !important;
                border: 1px solid #E2E8F0 !important;
                border-radius: 14px;
                padding: 0.9rem 1.1rem;
                height: 100%;
                box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            }
            .sifi-preview-box {
                background-color: #F1F5F9 !important;
                border: 1px dashed #1D4ED8 !important;
                border-radius: 12px;
                padding: 0.55rem 0.9rem;
                margin: 0.4rem 0 0.75rem 0;
            }
            div[data-testid="stMetric"] {
                background-color: #FFFFFF !important;
                border: 1px solid #E2E8F0 !important;
                border-radius: 14px !important;
                padding: 0.85rem 1rem !important;
                box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04) !important;
            }
            div[data-testid="stMetricLabel"] * {
                color: #475569 !important;
                font-size: 0.78rem !important;
                font-weight: 700 !important;
                text-transform: uppercase;
            }
            div[data-testid="stMetricValue"] * {
                color: #0F172A !important;
                font-weight: 700 !important;
            }
            div[data-testid="stExpander"], details, summary, summary * {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border-color: #E2E8F0 !important;
                border-radius: 12px !important;
            }
            div[data-baseweb="tab-list"] {
                background-color: #FFFFFF !important;
                padding: 6px;
                border-radius: 14px;
                border: 1px solid #E2E8F0 !important;
                gap: 6px;
            }
            button[data-baseweb="tab"] {
                background-color: transparent !important;
                border-radius: 10px !important;
                padding: 8px 16px !important;
                font-weight: 600 !important;
            }
            button[data-baseweb="tab"] * {
                color: #475569 !important;
            }
            button[data-baseweb="tab"][aria-selected="true"] {
                background-color: #1D4ED8 !important;
            }
            button[data-baseweb="tab"][aria-selected="true"] * {
                color: #FFFFFF !important;
            }
            input, textarea,
            div[data-baseweb="input"] > div,
            div[data-baseweb="base-input"],
            div[data-baseweb="select"] > div {
                background-color: #F8FAFC !important;
                color: #0F172A !important;
                -webkit-text-fill-color: #0F172A !important;
                border-color: #CBD5E1 !important;
                border-radius: 10px !important;
            }
            .stButton > button, .stDownloadButton > button {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border: 1px solid #CBD5E1 !important;
                border-radius: 10px !important;
                font-weight: 600 !important;
                padding: 0.48rem 0.95rem !important;
            }
            .stButton > button:hover, .stDownloadButton > button:hover {
                border-color: #1D4ED8 !important;
                background-color: #EFF6FF !important;
            }
            .stButton > button[kind="primary"] {
                background-color: #1D4ED8 !important;
                border-color: #1D4ED8 !important;
            }
            .stButton > button[kind="primary"] * {
                color: #FFFFFF !important;
            }
            div[data-testid="stAlert"], div[role="alert"], div[data-baseweb="notification"] {
                background-color: #EFF6FF !important;
                border: 1px solid #BFDBFE !important;
                border-left: 4px solid #1D4ED8 !important;
                border-radius: 12px !important;
            }
            div[data-testid="stAlert"] *, div[role="alert"] *, div[data-baseweb="notification"] * {
                color: #0F172A !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )



def _apply_plot_theme(
    fig: go.Figure,
    title: str,
    xaxis: str,
    yaxis: str,
    is_dark: bool,
    is_3d: bool = False,
) -> go.Figure:
    """Apply consistent Light/Dark styling, top margin, and horizontal legend."""
    template = "plotly_dark" if is_dark else "plotly_white"
    bg = "#1E293B" if is_dark else "#FFFFFF"
    fg = "#F8FAFC" if is_dark else "#0F172A"
    grid = "#334155" if is_dark else "#E2E8F0"
    zero = "#64748B" if is_dark else "#94A3B8"

    layout_kwargs: dict[str, Any] = {
        "title": dict(text=title, font=dict(size=15, color=fg), y=0.97, yanchor="top"),
        "template": template,
        "paper_bgcolor": bg,
        "plot_bgcolor": bg,
        "font": dict(color=fg),
        "margin": dict(l=15 if is_3d else 45, r=15 if is_3d else 20, t=70, b=40),
        "legend": dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(color=fg)),
    }
    if not is_3d:
        layout_kwargs["xaxis"] = dict(title=xaxis, showgrid=True, gridcolor=grid, zeroline=True, zerolinecolor=zero)
        layout_kwargs["yaxis"] = dict(title=yaxis, showgrid=True, gridcolor=grid, zeroline=True, zerolinecolor=zero)
    fig.update_layout(**layout_kwargs)
    return fig


def _download_csv(df: pd.DataFrame, filename: str, key: str) -> None:
    if df is None or df.empty:
        return
    st.download_button(
        "Download Results (.csv)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key,
    )


def _how_to_use_box(title: str, step1: str, step2: str, step3: str) -> None:
    """Render a crystal-clear 3-step beginner guide at the top of every tab."""
    st.info(
        f"**Quick 3-Step Guide — {title}**\n\n"
        f"1. **Pick or Load:** {step1}\n"
        f"2. **Edit Values:** {step2}\n"
        f"3. **Run & Read:** {step3}"
    )


def _tool_action_bar(tool_key: str) -> str | None:
    """Render full-width beginner action buttons at the top of a solver card."""
    c1, c2, c3 = st.columns(3)
    if c1.button("Load Beginner Example", key=f"{tool_key}_example", use_container_width=True):
        return "example"
    if c2.button("Run Calculation", key=f"{tool_key}_run_btn", type="primary", use_container_width=True):
        return "run"
    if c3.button("Clear Inputs", key=f"{tool_key}_clear_btn", use_container_width=True):
        return "clear"
    return None


def _equation_builder_and_preview(
    state_key: str,
    label: str,
    tokens: list[tuple[str, str]],
    help_text: str,
    preview_prefix: str = "",
    preview_suffix: str = "",
) -> str:
    """Render a math input box with one-tap symbol buttons and a live textbook LaTeX preview."""
    st.caption("**Tap to insert math symbols** (or type directly below):")
    btn_cols = st.columns(len(tokens))
    for idx, (btn_label, insert_str) in enumerate(tokens):
        if btn_cols[idx].button(btn_label, key=f"{state_key}_tok_{idx}", use_container_width=True):
            st.session_state[state_key] = f"{st.session_state.get(state_key, '')}{insert_str}"

    expr_val = st.text_input(label, key=state_key, help=help_text)

    # Live textbook preview so users immediately see if their formula is valid
    try:
        clean_preview = expr_val.replace("^", "**").strip()
        if any(op in clean_preview for op in ("<=", ">=", "<", ">", "=")):
            st.markdown(f"<div class='sifi-preview-box'><strong>Live Formula Preview:</strong> <code>{preview_prefix}{expr_val}{preview_suffix}</code></div>", unsafe_allow_html=True)
        else:
            parsed = sp.sympify(clean_preview, locals={"t": sp.Symbol("t"), "x": sp.Symbol("x"), "y": sp.Symbol("y")})
            st.markdown("<div class='sifi-preview-box'><strong>Live Textbook Preview:</strong></div>", unsafe_allow_html=True)
            st.latex(f"{preview_prefix}{sp.latex(parsed)}{preview_suffix}")
    except Exception:
        st.warning("Formula hint: Use `*` for multiply (e.g., `2*x`), `^` for powers (`x^2`), and functions like `sin(t)` or `exp(-t)`.")

    return expr_val


# ---------------------------------------------------------------------------
# Interactive Grid Conversion Helpers
# ---------------------------------------------------------------------------
def _matrix_to_df(mat: list[list[float]]) -> pd.DataFrame:
    n_rows = len(mat)
    n_cols = len(mat[0]) if n_rows else 0
    return pd.DataFrame(
        mat,
        index=[f"Row {i + 1}" for i in range(n_rows)],
        columns=[f"Col {j + 1}" for j in range(n_cols)],
    )


def _df_to_matrix(df: pd.DataFrame) -> list[list[float]]:
    clean = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return clean.to_numpy(dtype=float).tolist()


def _vector_to_df(vec: list[float], label_prefix: str = "Row") -> pd.DataFrame:
    return pd.DataFrame(
        {"Value": [float(v) for v in vec]},
        index=[f"{label_prefix} {i + 1}" for i in range(len(vec))],
    )


def _df_to_vector(df: pd.DataFrame) -> list[float]:
    clean = pd.to_numeric(df["Value"], errors="coerce").fillna(0.0)
    return clean.to_numpy(dtype=float).tolist()


def _fmt_num_complex(z: complex | float) -> str:
    c = complex(z)
    if abs(c.imag) < 1e-9:
        return f"{c.real:.3g}"
    sign = "+" if c.imag >= 0 else "-"
    return f"{c.real:.3g}{sign}{abs(c.imag):.3g}i"


def _sample_pca_dataset(kind: str) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 75
    f1 = rng.normal(0.0, 1.0, n)
    f2 = rng.normal(0.0, 1.0, n)
    if kind == "EV Telemetry":
        return pd.DataFrame(
            {
                "Pack_Voltage_V": np.round(395 + 10 * f1 + rng.normal(0, 1.2, n), 2),
                "Discharge_Current_A": np.round(140 - 22 * f1 + 8 * f2 + rng.normal(0, 3.0, n), 2),
                "Cell_Temp_C": np.round(36 - 4.2 * f1 + 2.5 * f2 + rng.normal(0, 0.8, n), 2),
                "Internal_Res_mOhm": np.round(19 + 1.5 * f2 + rng.normal(0, 0.4, n), 2),
                "Motor_RPM": np.round(4200 - 650 * f1 + 300 * f2 + rng.normal(0, 90, n), 1),
            }
        )
    if kind == "Stock Factor Returns":
        return pd.DataFrame(
            {
                "Market_Beta": np.round(1.1 + 0.35 * f1 + rng.normal(0, 0.08, n), 3),
                "Momentum_Ret": np.round(0.08 + 0.04 * f1 + 0.03 * f2 + rng.normal(0, 0.01, n), 4),
                "Value_Spread": np.round(0.03 - 0.025 * f1 + 0.03 * f2 + rng.normal(0, 0.008, n), 4),
                "Quality_ROE": np.round(0.18 + 0.03 * f2 + rng.normal(0, 0.012, n), 4),
                "Realized_Vol": np.round(0.22 - 0.05 * f1 + 0.02 * f2 + rng.normal(0, 0.015, n), 4),
            }
        )
    return pd.DataFrame(
        {
            "x1": np.round(10 + 3.0 * f1 + rng.normal(0, 0.6, n), 3),
            "x2": np.round(25 + 6.0 * f1 + rng.normal(0, 1.1, n), 3),
            "x3": np.round(5 - 2.0 * f1 + 2.5 * f2 + rng.normal(0, 0.7, n), 3),
            "x4": np.round(12 + 1.8 * f2 + rng.normal(0, 0.9, n), 3),
        }
    )


def _sample_spc_dataset(kind: str) -> tuple[list[float], float, float]:
    rng = np.random.default_rng(7)
    if kind == "CNC Tolerance Logs (mm)":
        pts = np.concatenate([rng.normal(25.00, 0.014, 28), [25.09, 24.91]])
        return np.round(pts, 4).tolist(), 24.95, 25.05
    pts = np.concatenate([rng.normal(415.0, 18.0, 27), [540.0, 565.0, 320.0]])
    return np.round(pts, 2).tolist(), 350.0, 500.0


# ---------------------------------------------------------------------------
# Sidebar Controls: Light/Dark Theme Toggle & Mode Switcher
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## SIFI Studio")
    st.caption("Applied Math & Engineering Workspace")
    st.divider()

    theme_choice = "Classic Light"
    is_dark = False
    mode = st.radio(
        "Choose Workspace Mode",
        ["Academic Math Mode", "Real-World Industry Mode"],
        index=0,
        key="workspace_mode",
        help="Academic Mode solves textbook math; Industry Mode runs real engineering & finance simulators.",
    )
    is_industry = mode == "Real-World Industry Mode"

    st.divider()
    st.markdown("**Where to Find Tools:**")
    if is_industry:
        st.markdown(
            "- **Tab 1:** PCA & DC Power Grids\n"
            "- **Tab 2:** Project IRR (₹) & Options Vol\n"
            "- **Tab 3:** EV Battery & Resonance\n"
            "- **Tab 4:** Sensor Quality (Cp/Cpk)"
        )
    else:
        st.markdown(
            "- **Tab 1:** Eigenvalues, Ax=b & PCA\n"
            "- **Tab 2:** Roots, Inequalities & IRR\n"
            "- **Tab 3:** 1st/Higher-Order ODEs\n"
            "- **Tab 4:** Complex, Vectors, Base-N & Stats"
        )
    st.success("Tip: Every tool starts pre-loaded. Click **Load Beginner Example** anytime to reset!")

_inject_theme_css(is_dark)

# Header & Interactive "Where Is What & How to Enter Equations" Navigator
header_title_color = "#F8FAFC" if is_dark else "#0F172A"
header_sub_color = "#CBD5E1" if is_dark else "#475569"
st.markdown(
    f"""
    <div class="sifi-header">
        <span class="sifi-badge">{mode} · {theme_choice}</span>
        <h1 style="margin:0; font-size:1.85rem; color:{header_title_color};">SIFI Calculator — Applied Math & Engineering Suite</h1>
        <p style="margin:0.25rem 0 0 0; color:{header_sub_color};">
            Visual, beginner-friendly workspace for linear algebra, calculus, finance, and engineering simulations.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Where Is What & How to Enter Equations or Numbers (Click to Expand / Collapse)", expanded=True):
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown(
            "<div class='sifi-guide-card'>"
            "<strong>1. Where Everything Lives</strong><br>"
            "• <b>Left Sidebar:</b> Switch <i>Light/Dark Mode</i> or toggle between <i>Academic Math</i> and <i>Real-World Industry</i>.<br>"
            "• <b>4 Top Tabs:</b> Organized by topic—Matrices, Equations/Finance, ODEs/Simulators, and Stats/Vectors."
            "</div>",
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            "<div class='sifi-guide-card'>"
            "<strong>2. How to Enter Numbers & Matrices</strong><br>"
            "• <b>No brackets or commas needed:</b> Double-click any cell inside the spreadsheet grids to type numbers.<br>"
            "• <b>Sliders & Spinners:</b> Drag sliders or click <code>+ / -</code> on number boxes for instant updates."
            "</div>",
            unsafe_allow_html=True,
        )
    with g3:
        st.markdown(
            "<div class='sifi-guide-card'>"
            "<strong>3. How to Enter Equations</strong><br>"
            "• <b>Pick a Preset first</b> from the dropdown, or choose <i>Custom</i>.<br>"
            "• Use <code>*</code> to multiply (<code>2*x</code>), <code>^</code> for powers (<code>x^3</code>), and tap the symbol buttons for <code>sin</code>, <code>cos</code>, <code>exp</code>."
            "</div>",
            unsafe_allow_html=True,
        )

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Active Mode", "Industry" if is_industry else "Academic")
kpi2.metric("UI Style", "Classic Light")
kpi3.metric("Tools Ready", "8 Applied" if is_industry else "15 Core")
kpi4.metric("Input Style", "Grids + Presets")


# ---------------------------------------------------------------------------
# Shared PCA Renderer
# ---------------------------------------------------------------------------
def _render_pca_tool(prefix: str, default_dataset: str) -> None:
    df_key = f"{prefix}_pca_df"
    run_key = f"{prefix}_pca_run"
    ds_key = f"{prefix}_pca_dataset"
    up_key = f"{prefix}_pca_upload"

    st.session_state.setdefault(df_key, _sample_pca_dataset(default_dataset))
    st.session_state.setdefault(run_key, True)

    action = _tool_action_bar(f"{prefix}_pca")
    if action == "example":
        chosen = st.session_state.get(ds_key, default_dataset)
        if chosen == "Custom CSV Upload":
            chosen = default_dataset
        st.session_state[df_key] = _sample_pca_dataset(chosen)
        st.session_state[run_key] = True
    elif action == "run":
        st.session_state[run_key] = True
    elif action == "clear":
        st.session_state[df_key] = pd.DataFrame()
        st.session_state[run_key] = False

    c1, c2 = st.columns([1.4, 2.0])
    with c1:
        options = ["EV Telemetry", "Stock Factor Returns", "Academic Multivariate", "Custom CSV Upload"]
        dataset_choice = st.selectbox(
            "Step 1: Choose a Sample Dataset",
            options,
            index=options.index(default_dataset),
            key=ds_key,
            help="Pick a built-in dataset or choose Custom CSV Upload to analyze your own file.",
        )
    with c2:
        uploaded_pca = st.file_uploader(
            "Step 2 (Optional): Upload Your Own CSV File",
            type=["csv"],
            key=up_key,
            help="Upload any CSV containing at least 2 rows of numeric columns.",
        )

    if uploaded_pca is not None:
        st.session_state[df_key] = pd.read_csv(uploaded_pca)
        st.session_state[run_key] = True
    elif dataset_choice != "Custom CSV Upload" and st.session_state.get(f"{prefix}_last_ds") != dataset_choice:
        st.session_state[df_key] = _sample_pca_dataset(dataset_choice)
        st.session_state[f"{prefix}_last_ds"] = dataset_choice
        st.session_state[run_key] = True

    if not st.session_state.get(run_key, False) or st.session_state[df_key].empty:
        st.info("Inputs cleared. Choose a sample dataset or click **Load Beginner Example** to run PCA.")
        return

    try:
        pca_res = run_pca(st.session_state[df_key])
        var_df = pca_res["variance_df"]
        scores_df = pca_res["scores_df"]
        loadings_df = pca_res["loadings_df"]

        pc1_pct = pca_res["explained_variance_ratio"][0] * 100.0
        pc2_pct = pca_res["explained_variance_ratio"][1] * 100.0 if pca_res["n_features"] >= 2 else 0.0
        cum2_pct = pc1_pct + pc2_pct

        km1, km2, km3, km4 = st.columns(4)
        km1.metric("Samples", str(pca_res["n_samples"]))
        km2.metric("Features", str(pca_res["n_features"]))
        km3.metric("PC1 Var", f"{pc1_pct:.1f}%")
        km4.metric("PC1+PC2", f"{cum2_pct:.1f}%")

        col_scree, col_scatter = st.columns(2)
        with col_scree:
            fig_scree = go.Figure()
            fig_scree.add_trace(
                go.Bar(x=var_df["Component"], y=var_df["Explained Variance Ratio"] * 100.0, name="Individual (%)", marker_color="#3B82F6")
            )
            fig_scree.add_trace(
                go.Scatter(x=var_df["Component"], y=var_df["Cumulative Variance Ratio"] * 100.0, mode="lines+markers", name="Cumulative (%)", line=dict(color="#EF4444", width=2.5))
            )
            _apply_plot_theme(fig_scree, "Explained Variance Scree Plot", "Principal Component", "Variance (%)", is_dark)
            st.plotly_chart(fig_scree, use_container_width=True)

        with col_scatter:
            if pca_res["n_features"] >= 2:
                fig_pc = px.scatter(scores_df, x="PC1", y="PC2", color_discrete_sequence=["#3B82F6"])
                _apply_plot_theme(fig_pc, "2D Principal Component Scatter", f"PC1 ({pc1_pct:.1f}%)", f"PC2 ({pc2_pct:.1f}%)", is_dark)
            else:
                fig_pc = px.scatter(scores_df, y="PC1", color_discrete_sequence=["#3B82F6"])
                _apply_plot_theme(fig_pc, "1D Principal Component Scatter", "Sample", "PC1", is_dark)
            st.plotly_chart(fig_pc, use_container_width=True)

        st.dataframe(var_df, use_container_width=True, hide_index=True)
        _download_csv(scores_df.reset_index(), f"{prefix}_pca_scores.csv", key=f"dl_{prefix}_pca")

        top_feat = loadings_df["PC1"].abs().idxmax()
        st.success(
            f"**Plain-English Summary:** Keeping just the first 2 principal components preserves {cum2_pct:.1f}% of the original "
            f"{pca_res['n_features']}-feature variance, led most strongly by `{top_feat}`."
        )
        with st.expander("View Step-by-Step Derivation"):
            st.markdown(
                f"Standardized **{pca_res['n_samples']} samples** across **{pca_res['n_features']} features** "
                "using $Z = (X - \\mu) / s$, then computed covariance eigenvectors $\\Sigma = V \\Lambda V^T$."
            )
            st.dataframe(loadings_df, use_container_width=True)
    except Exception as exc:
        st.error(f"PCA Error: {exc}")


# ---------------------------------------------------------------------------
# REAL-WORLD INDUSTRY MODE TABS
# ---------------------------------------------------------------------------
def _render_industry_tab1_pca_grid() -> None:
    _how_to_use_box(
        "Data Science PCA & Power Grids",
        "Choose a built-in dataset (EV Telemetry or Stock Factors) or select a 3-Bus/4-Bus microgrid preset.",
        "Double-click any cell in the conductance matrix G or current vector b to change values—no brackets needed.",
        "Click Run Calculation to see voltage stability, power losses, and plain-English takeaways.",
    )

    st.subheader("1. CSV Feature Reduction (PCA)")
    _render_pca_tool("ind", "EV Telemetry")

    st.divider()
    st.subheader("2. DC Power Grid Load Flow (Microgrid Nodal Solver)")

    grid_presets = {
        "3-Bus Microgrid (400V)": ([[16.0, -4.0, -2.0], [-4.0, 10.0, -4.0], [-2.0, -4.0, 8.0]], [4020.0, 760.0, 770.0], 400.0),
        "4-Bus Microgrid (400V)": ([[18.0, -5.0, -3.0, 0.0], [-5.0, 14.0, -3.0, -4.0], [-3.0, -3.0, 15.0, -4.0], [0.0, -4.0, -4.0, 12.0]], [4040.0, 755.0, 1980.0, 1565.0], 400.0),
    }

    st.session_state.setdefault("ind_grid_G_df", _matrix_to_df(grid_presets["3-Bus Microgrid (400V)"][0]))
    st.session_state.setdefault("ind_grid_b_df", _vector_to_df(grid_presets["3-Bus Microgrid (400V)"][1], "Bus"))
    st.session_state.setdefault("ind_grid_vslack", 400.0)
    st.session_state.setdefault("ind_grid_run", True)

    def _set_grid(preset_name: str) -> None:
        g_m, b_v, v_s = grid_presets[preset_name]
        st.session_state["ind_grid_G_df"] = _matrix_to_df(g_m)
        st.session_state["ind_grid_b_df"] = _vector_to_df(b_v, "Bus")
        st.session_state["ind_grid_vslack"] = v_s
        st.session_state.pop("ind_grid_G_editor", None)
        st.session_state.pop("ind_grid_b_editor", None)

    action = _tool_action_bar("ind_grid")
    if action == "example":
        _set_grid(st.session_state.get("ind_grid_preset", "3-Bus Microgrid (400V)"))
        st.session_state["ind_grid_run"] = True
    elif action == "run":
        st.session_state["ind_grid_run"] = True
    elif action == "clear":
        n_b = len(st.session_state["ind_grid_G_df"])
        st.session_state["ind_grid_G_df"] = _matrix_to_df(np.eye(n_b).tolist())
        st.session_state["ind_grid_b_df"] = _vector_to_df([0.0] * n_b, "Bus")
        st.session_state.pop("ind_grid_G_editor", None)
        st.session_state.pop("ind_grid_b_editor", None)
        st.session_state["ind_grid_run"] = False

    gc1, gc2, gc3, gc4 = st.columns(4)
    preset_g = gc1.selectbox(
        "Microgrid Preset",
        list(grid_presets.keys()),
        key="ind_grid_preset",
        help="Select a 3-bus or 4-bus 400V DC microgrid network.",
    )
    if st.session_state.get("ind_grid_last_preset") != preset_g:
        _set_grid(preset_g)
        st.session_state["ind_grid_last_preset"] = preset_g
        st.session_state["ind_grid_run"] = True

    grid_method = gc2.selectbox("Method", ["gauss_seidel", "jacobi"], key="ind_grid_method", help="Gauss-Seidel updates bus voltages sequentially for faster convergence.")
    v_slack = gc3.number_input("Slack Bus (V)", min_value=12.0, max_value=1500.0, key="ind_grid_vslack", help="Nominal reference voltage at the main feeder bus.")
    grid_tol = gc4.number_input("Tolerance", min_value=1e-10, max_value=1e-2, value=1e-6, format="%.1e", key="ind_grid_tol", help="Stopping accuracy for iterative voltage updates.")

    col_ga, col_gb = st.columns([2.0, 1.0])
    with col_ga:
        st.caption("**Bus Conductance Matrix G (Siemens)** — double-click any cell to edit:")
        edited_G = st.data_editor(st.session_state["ind_grid_G_df"], use_container_width=True, key="ind_grid_G_editor")
    with col_gb:
        st.caption("**Net Bus Injection Vector b (Amps)** — double-click to edit:")
        edited_b = st.data_editor(st.session_state["ind_grid_b_df"], use_container_width=True, key="ind_grid_b_editor")

    if not st.session_state.get("ind_grid_run", False):
        st.info("Grid inputs reset. Edit values or click **Load Beginner Example** and **Run Calculation**.")
        return

    try:
        grid_res = solve_dc_power_grid(
            _df_to_matrix(edited_G),
            _df_to_vector(edited_b),
            slack_voltage=float(v_slack),
            method=grid_method,
            tol=float(grid_tol),
        )
        gm1, gm2, gm3, gm4 = st.columns(4)
        gm1.metric("Status", "Converged" if grid_res["converged"] else "Check")
        gm2.metric("Iter", str(grid_res["iterations"]))
        gm3.metric("Min Bus (V)", f"{grid_res['min_bus_voltage']:.2f} V")
        gm4.metric("Losses (kW)", f"{grid_res['total_loss_kw']:.3f} kW")

        bus_df = grid_res["bus_df"]
        iter_df = grid_res["iterations_df"]
        col_tbl, col_plt = st.columns([1.05, 1.25])
        with col_tbl:
            st.dataframe(bus_df, use_container_width=True, hide_index=True)
            if not grid_res["branch_df"].empty:
                st.dataframe(grid_res["branch_df"], use_container_width=True, hide_index=True)
            _download_csv(bus_df, "dc_microgrid_bus_voltages.csv", key="dl_ind_grid_csv")
        with col_plt:
            if not iter_df.empty:
                fig_grid = go.Figure()
                for col in [c for c in iter_df.columns if c.startswith("x_")]:
                    fig_grid.add_trace(go.Scatter(x=iter_df["Iteration"], y=iter_df[col], mode="lines+markers", name=f"Bus {col.split('_')[1]} (V)"))
                _apply_plot_theme(fig_grid, "DC Bus Voltage Convergence", "Iteration", "Voltage (V)", is_dark)
                st.plotly_chart(fig_grid, use_container_width=True)

        if grid_res["converged"]:
            st.success(
                f"**Plain-English Summary:** All buses stabilized in {grid_res['iterations']} iterations; the weakest bus sits at "
                f"{grid_res['min_bus_voltage']:.2f} V ({grid_res['max_voltage_drop_pct']:.2f}% drop) with {grid_res['total_loss_kw']:.3f} kW line loss."
            )
        else:
            st.warning(f"**Plain-English Summary:** {grid_res['message']}")

        with st.expander("View Step-by-Step Derivation"):
            st.latex(r"G\,\mathbf{V} = \mathbf{b}, \quad P_{\text{loss}} = \sum_{i<j} g_{ij}(V_i - V_j)^2 + \sum_i g_{i,\text{slack}}(V_{\text{slack}} - V_i)^2")
            st.dataframe(iter_df, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"DC Power Grid Error: {exc}")


def _render_industry_tab2_quant_finance() -> None:
    _how_to_use_box(
        "Quant Finance (IRR & Volatility)",
        "Select a project preset (EV Charging Hub or Solar Plant) or an option contract preset (NIFTY Call/Put).",
        "Click any cell in the Cash Flow table to edit ₹ amounts (use a negative number like -4500000 for Year 0 investment).",
        "Drag the WACC slider or click Run Calculation to inspect IRR %, NPV (₹), and Option Greeks.",
    )

    st.subheader("1. Capital Budgeting & Project IRR (₹)")
    cf_presets = {
        "EV Fast-Charging Hub (₹ Lakhs)": pd.DataFrame({"Year": [0, 1, 2, 3, 4, 5], "Cash Flow (₹)": [-4500000.0, 1150000.0, 1350000.0, 1550000.0, 1650000.0, 1800000.0]}),
        "Solar Rooftop Plant (₹ Crores)": pd.DataFrame({"Year": [0, 1, 2, 3, 4, 5], "Cash Flow (₹)": [-25000000.0, 6200000.0, 6800000.0, 7200000.0, 7500000.0, 7900000.0]}),
    }

    st.session_state.setdefault("ind_cf_df", cf_presets["EV Fast-Charging Hub (₹ Lakhs)"].copy())
    st.session_state.setdefault("ind_cf_run", True)

    action_cf = _tool_action_bar("ind_cf")
    if action_cf == "example":
        chosen_cf = st.session_state.get("ind_cf_preset", "EV Fast-Charging Hub (₹ Lakhs)")
        st.session_state["ind_cf_df"] = cf_presets[chosen_cf].copy()
        st.session_state.pop("ind_cf_editor", None)
        st.session_state["ind_cf_run"] = True
    elif action_cf == "run":
        st.session_state["ind_cf_run"] = True
    elif action_cf == "clear":
        st.session_state["ind_cf_df"] = pd.DataFrame({"Year": [0, 1, 2], "Cash Flow (₹)": [0.0, 0.0, 0.0]})
        st.session_state.pop("ind_cf_editor", None)
        st.session_state["ind_cf_run"] = False

    fc1, fc2 = st.columns(2)
    cf_choice = fc1.selectbox("Project Preset", list(cf_presets.keys()), key="ind_cf_preset", help="Pick an Indian infrastructure benchmark in Lakhs or Crores (₹).")
    wacc_pct = fc2.slider("Discount Rate / WACC (%)", 1.0, 35.0, 12.0, step=0.5, key="ind_wacc", help="Your required annual return / cost of capital.")

    if st.session_state.get("ind_last_cf_choice") != cf_choice:
        st.session_state["ind_cf_df"] = cf_presets[cf_choice].copy()
        st.session_state["ind_last_cf_choice"] = cf_choice
        st.session_state.pop("ind_cf_editor", None)
        st.session_state["ind_cf_run"] = True

    col_edit, col_chart = st.columns([1.0, 1.35])
    with col_edit:
        st.caption("**Annual Cash Flows (₹)** — Year 0 is negative initial investment:")
        edited_cf_df = st.data_editor(
            st.session_state["ind_cf_df"],
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="ind_cf_editor",
        )

    if st.session_state.get("ind_cf_run", False):
        try:
            flows = pd.to_numeric(edited_cf_df["Cash Flow (₹)"], errors="coerce").dropna().to_numpy(dtype=float)
            irr_res = solve_irr(flows, discount_rate=float(wacc_pct) / 100.0)
            irr_str = f"{irr_res['irr_percent']:.2f}%" if irr_res["irr_percent"] is not None else "N/A"
            npv_val = irr_res["npv_at_discount_rate"]
            pb_val = irr_res["simple_payback_years"]
            dpb_val = irr_res["discounted_payback_years"]

            im1, im2, im3, im4 = st.columns(4)
            im1.metric("IRR (%)", irr_str)
            im2.metric("NPV (₹)", f"₹{npv_val:,.0f}")
            im3.metric("Payback", f"{pb_val:.2f} yrs" if pb_val is not None else "> Horizon")
            im4.metric("Disc Payback", f"{dpb_val:.2f} yrs" if dpb_val is not None else "> Horizon")

            with col_chart:
                curve_df = irr_res["npv_curve_df"]
                fig_irr = go.Figure()
                fig_irr.add_trace(go.Scatter(x=curve_df["Discount Rate (%)"], y=curve_df["NPV"], mode="lines", line=dict(color="#3B82F6", width=2.5), name="NPV(r)"))
                fig_irr.add_hline(y=0, line_color="#64748B", line_dash="dash")
                fig_irr.add_trace(go.Scatter(x=[float(wacc_pct)], y=[npv_val], mode="markers", marker=dict(size=10, color="#10B981"), name=f"WACC ({wacc_pct:.1f}%)"))
                if irr_res["irr_percent"] is not None:
                    fig_irr.add_trace(go.Scatter(x=[irr_res["irr_percent"]], y=[0.0], mode="markers", marker=dict(size=10, color="#EF4444"), name=f"IRR ({irr_res['irr_percent']:.1f}%)"))
                _apply_plot_theme(fig_irr, "NPV vs. Discount Rate Profile (₹)", "Discount Rate (%)", "NPV (₹)", is_dark)
                st.plotly_chart(fig_irr, use_container_width=True)

            sched_df = irr_res["schedule_df"]
            _download_csv(sched_df, "project_capital_budgeting.csv", key="dl_ind_irr_csv")

            if irr_res["irr_percent"] is not None and npv_val > 0:
                st.success(
                    f"**Plain-English Summary:** At a {wacc_pct:.1f}% hurdle rate, this project earns {irr_res['irr_percent']:.2f}% per year "
                    f"and creates ₹{npv_val:,.0f} in today's value."
                )
            elif irr_res["irr_percent"] is not None:
                st.warning(f"**Plain-English Summary:** Project IRR ({irr_res['irr_percent']:.2f}%) falls below your {wacc_pct:.1f}% hurdle rate (NPV = ₹{npv_val:,.0f}).")
            else:
                st.info(f"**Plain-English Summary:** {irr_res['message']}")

            with st.expander("View Step-by-Step Derivation"):
                st.latex(r"\text{NPV}(r) = \sum_{t=0}^{N-1} \frac{CF_t}{(1 + r)^t}, \quad \text{IRR: } \text{NPV}(r^*) = 0")
                st.dataframe(sched_df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Capital Budgeting Error: {exc}")
    else:
        with col_chart:
            st.info("Enter project cash flows on the left and click **Run Calculation**.")

    st.divider()
    st.subheader("2. Options Implied Volatility (NIFTY / Equity Black-Scholes)")

    opt_presets = {
        "NIFTY ATM Call (Spot 24,500)": {"price": 345.0, "S": 24500.0, "K": 24500.0, "T": 0.082, "r": 0.068, "type": "call"},
        "NIFTY OTM Put (Spot 24,500)": {"price": 195.0, "S": 24500.0, "K": 24000.0, "T": 0.082, "r": 0.068, "type": "put"},
        "Equity Call (Spot ₹2,850)": {"price": 112.0, "S": 2850.0, "K": 2900.0, "T": 0.25, "r": 0.07, "type": "call"},
    }
    st.session_state.setdefault("ind_iv_price", 345.0)
    st.session_state.setdefault("ind_iv_S", 24500.0)
    st.session_state.setdefault("ind_iv_K", 24500.0)
    st.session_state.setdefault("ind_iv_T", 0.082)
    st.session_state.setdefault("ind_iv_r", 0.068)
    st.session_state.setdefault("ind_iv_type", "call")
    st.session_state.setdefault("ind_iv_run", True)

    def _apply_opt(name: str) -> None:
        p = opt_presets[name]
        st.session_state["ind_iv_price"] = p["price"]
        st.session_state["ind_iv_S"] = p["S"]
        st.session_state["ind_iv_K"] = p["K"]
        st.session_state["ind_iv_T"] = p["T"]
        st.session_state["ind_iv_r"] = p["r"]
        st.session_state["ind_iv_type"] = p["type"]

    action_iv = _tool_action_bar("ind_iv")
    if action_iv == "example":
        _apply_opt(st.session_state.get("ind_iv_preset", "NIFTY ATM Call (Spot 24,500)"))
        st.session_state["ind_iv_run"] = True
    elif action_iv == "run":
        st.session_state["ind_iv_run"] = True
    elif action_iv == "clear":
        st.session_state["ind_iv_price"] = 1.0
        st.session_state["ind_iv_S"] = 100.0
        st.session_state["ind_iv_K"] = 100.0
        st.session_state["ind_iv_T"] = 0.25
        st.session_state["ind_iv_r"] = 0.05
        st.session_state["ind_iv_run"] = False

    st.selectbox(
        "Option Contract Preset",
        list(opt_presets.keys()),
        key="ind_iv_preset",
        on_change=lambda: _apply_opt(st.session_state["ind_iv_preset"]),
        help="Pick a NIFTY or Indian equity option preset.",
    )

    i1, i2, i3, i4, i5, i6 = st.columns(6)
    mkt_p = i1.number_input("Price", min_value=0.05, key="ind_iv_price", format="%.2f", help="Observed market premium of the option.")
    spot_s = i2.number_input("Spot (S)", min_value=1.0, key="ind_iv_S", format="%.2f", help="Current underlying index or stock price.")
    strike_k = i3.number_input("Strike (K)", min_value=1.0, key="ind_iv_K", format="%.2f", help="Contract exercise price.")
    time_t = i4.number_input("T (yrs)", min_value=0.005, key="ind_iv_T", format="%.3f", help="Time to expiry in years (e.g., 30 days ≈ 0.082).")
    rate_r = i5.number_input("Rate (r)", key="ind_iv_r", format="%.4f", help="Annualized risk-free rate as a decimal (e.g., 0.068 = 6.8%).")
    opt_type = i6.selectbox("Type", ["call", "put"], key="ind_iv_type", help="Call gains when price rises; Put gains when price falls.")

    if not st.session_state.get("ind_iv_run", False):
        st.info("Inputs reset. Click **Load Beginner Example** or **Run Calculation**.")
        return

    try:
        iv_res = solve_implied_vol(float(mkt_p), float(spot_s), float(strike_k), float(time_t), float(rate_r), opt_type)
        if iv_res["converged"]:
            g = iv_res["greeks"]
            vm1, vm2, vm3, vm4 = st.columns(4)
            vm1.metric("Implied Vol", f"{iv_res['implied_volatility_percent']:.2f}%")
            vm2.metric("Model Price", f"{iv_res['bs_price']:.2f}")
            vm3.metric("Delta (Δ)", f"{g['delta']:.4f}")
            vm4.metric("Vega (ν/1%)", f"{g['vega'] * 0.01:.2f}")

            greeks_df = pd.DataFrame([{"Greek": k.title(), "Value": v} for k, v in g.items()])
            st.dataframe(greeks_df, use_container_width=True, hide_index=True)
            _download_csv(greeks_df, "options_implied_vol_greeks.csv", key="dl_ind_iv_csv")

            st.success(
                f"**Plain-English Summary:** Traders are pricing in {iv_res['implied_volatility_percent']:.2f}% annualized volatility; "
                f"a 1-point spot move shifts the option by {g['delta']:.2f}, and a +1% volatility rise adds {g['vega'] * 0.01:.2f}."
            )
        else:
            st.warning(f"**Plain-English Summary:** {iv_res['message']}")
        with st.expander("View Step-by-Step Derivation"):
            st.markdown(iv_res["message"])
            st.latex(r"C = S\Phi(d_1) - Ke^{-rT}\Phi(d_2)")
    except Exception as exc:
        st.error(f"Implied Volatility Error: {exc}")


def _render_industry_tab3_thermal_resonance() -> None:
    _how_to_use_box(
        "EV Thermal & Structural Dynamics",
        "Pick a preset scenario (e.g., 150 kW DC Fast Charge or EV Quarter-Car Suspension).",
        "Drag any slider left or right—no equations or formulas need to be typed.",
        "Watch the red 45°C Thermal Runaway line and resonance frequency peak update in real time.",
    )

    st.subheader("1. EV Battery Pack Thermal Simulator")
    bat_presets = {
        "150 kW DC Fast Charge": {"Tinit": 54.0, "Tamb": 28.0, "k": 0.0016, "P": 620.0, "C": 45000.0, "dur": 45.0},
        "Summer Highway Climb": {"Tinit": 48.0, "Tamb": 38.0, "k": 0.0011, "P": 850.0, "C": 48000.0, "dur": 60.0},
    }
    st.session_state.setdefault("ind_bat_Tinit", 54.0)
    st.session_state.setdefault("ind_bat_Tamb", 28.0)
    st.session_state.setdefault("ind_bat_k", 0.0016)
    st.session_state.setdefault("ind_bat_P", 620.0)
    st.session_state.setdefault("ind_bat_C", 45000.0)
    st.session_state.setdefault("ind_bat_dur", 45.0)
    st.session_state.setdefault("ind_bat_run", True)

    def _apply_bat(name: str) -> None:
        p = bat_presets[name]
        st.session_state["ind_bat_Tinit"] = p["Tinit"]
        st.session_state["ind_bat_Tamb"] = p["Tamb"]
        st.session_state["ind_bat_k"] = p["k"]
        st.session_state["ind_bat_P"] = p["P"]
        st.session_state["ind_bat_C"] = p["C"]
        st.session_state["ind_bat_dur"] = p["dur"]

    action_bat = _tool_action_bar("ind_bat")
    if action_bat == "example":
        _apply_bat(st.session_state.get("ind_bat_preset", "150 kW DC Fast Charge"))
        st.session_state["ind_bat_run"] = True
    elif action_bat == "run":
        st.session_state["ind_bat_run"] = True
    elif action_bat == "clear":
        st.session_state["ind_bat_Tinit"] = 25.0
        st.session_state["ind_bat_Tamb"] = 25.0
        st.session_state["ind_bat_k"] = 0.0010
        st.session_state["ind_bat_P"] = 0.0
        st.session_state["ind_bat_run"] = False

    st.selectbox(
        "EV Thermal Scenario",
        list(bat_presets.keys()),
        key="ind_bat_preset",
        on_change=lambda: _apply_bat(st.session_state["ind_bat_preset"]),
        help="Load a realistic EV charging or driving thermal scenario.",
    )

    b1, b2, b3 = st.columns(3)
    T_amb = b1.slider("Ambient Temp (°C)", 0.0, 48.0, key="ind_bat_Tamb", help="Outside air or coolant loop baseline temperature.")
    heat_w = b2.slider("Fast-Charge Heat Load (W)", 0.0, 2000.0, key="ind_bat_P", help="Internal I²R heat generated inside the battery pack.")
    k_cool = b3.slider("Cooling Coeff k (1/s)", 0.0002, 0.01, format="%.4f", key="ind_bat_k", help="Higher k removes heat faster into the coolant.")

    b4, b5, b6 = st.columns(3)
    T_init = b4.slider("Initial Pack Temp (°C)", 20.0, 75.0, key="ind_bat_Tinit", help="Starting cell temperature at t = 0.")
    therm_c = b5.slider("Thermal Mass C (J/K)", 15000.0, 100000.0, key="ind_bat_C", help="Heat capacity of the battery pack.")
    dur_min = b6.slider("Duration (min)", 5.0, 120.0, key="ind_bat_dur", help="Simulation window length in minutes.")

    if st.session_state.get("ind_bat_run", False):
        try:
            bat_res = simulate_battery_cooling(T_init, T_amb, k_cool, heat_w, therm_c, dur_min)
            safe_txt = f"{bat_res['time_to_safe_min']:.1f} min" if bat_res["time_to_safe_min"] is not None else "Not Reached"
            bm1, bm2, bm3, bm4 = st.columns(4)
            bm1.metric("Peak Temp", f"{bat_res['peak_temp']:.2f} °C")
            bm2.metric("Steady Temp", f"{bat_res['steady_state_temp']:.2f} °C")
            bm3.metric("Safe Time", safe_txt)
            bm4.metric("Status", "Safe" if bat_res["final_temp"] < 45.0 else "Runaway Risk")

            fig_bat = go.Figure()
            max_y = max(55.0, bat_res["peak_temp"] + 5.0)
            fig_bat.add_hrect(y0=45.0, y1=max_y, fillcolor="#EF4444", opacity=0.14, line_width=0)
            fig_bat.add_hline(y=45.0, line_dash="dash", line_color="#EF4444", line_width=2.2, annotation_text="45°C Thermal Runaway Warning")
            fig_bat.add_trace(go.Scatter(x=bat_res["time_min"], y=bat_res["temperature_c"], mode="lines", line=dict(color="#3B82F6", width=2.8), name="Cell Temp (°C)"))
            _apply_plot_theme(fig_bat, "EV Battery Cell Temperature vs. Time", "Time (min)", "Temperature (°C)", is_dark)
            st.plotly_chart(fig_bat, use_container_width=True)
            _download_csv(bat_res["df"], "ev_battery_thermal_profile.csv", key="dl_ind_bat_csv")

            if bat_res["steady_state_temp"] < 45.0:
                st.success(f"**Plain-English Summary:** Cooling keeps equilibrium temperature at {bat_res['steady_state_temp']:.1f}°C (safely under 45°C); safe zone reached in {safe_txt}.")
            else:
                st.warning(f"**Plain-English Summary:** Heat load ({heat_w:.0f} W) overpowers cooling, driving equilibrium to {bat_res['steady_state_temp']:.1f}°C above the 45°C warning threshold.")
            with st.expander("View Step-by-Step Derivation"):
                st.markdown(bat_res["message"])
                st.latex(bat_res["analytical_latex"])
        except Exception as exc:
            st.error(f"EV Thermal Error: {exc}")
    else:
        st.info("Thermal inputs reset. Move sliders or click **Run Calculation**.")

    st.divider()
    st.subheader("2. Vehicle Suspension & Bridge Resonance")

    res_presets = {
        "EV Quarter-Car Suspension": {"m": 320.0, "c": 1450.0, "k": 28000.0, "f0": 1200.0},
        "Pedestrian Footbridge Deck": {"m": 850.0, "c": 420.0, "k": 45000.0, "f0": 1800.0},
    }
    st.session_state.setdefault("ind_res_m", 320.0)
    st.session_state.setdefault("ind_res_c", 1450.0)
    st.session_state.setdefault("ind_res_k", 28000.0)
    st.session_state.setdefault("ind_res_f0", 1200.0)
    st.session_state.setdefault("ind_res_run", True)

    def _apply_res(name: str) -> None:
        p = res_presets[name]
        st.session_state["ind_res_m"] = p["m"]
        st.session_state["ind_res_c"] = p["c"]
        st.session_state["ind_res_k"] = p["k"]
        st.session_state["ind_res_f0"] = p["f0"]

    action_res = _tool_action_bar("ind_res")
    if action_res == "example":
        _apply_res(st.session_state.get("ind_res_preset", "EV Quarter-Car Suspension"))
        st.session_state["ind_res_run"] = True
    elif action_res == "run":
        st.session_state["ind_res_run"] = True
    elif action_res == "clear":
        st.session_state["ind_res_m"] = 100.0
        st.session_state["ind_res_c"] = 0.0
        st.session_state["ind_res_k"] = 1000.0
        st.session_state["ind_res_f0"] = 100.0
        st.session_state["ind_res_run"] = False

    st.selectbox(
        "Structural Scenario",
        list(res_presets.keys()),
        key="ind_res_preset",
        on_change=lambda: _apply_res(st.session_state["ind_res_preset"]),
        help="Choose a vehicle suspension or footbridge vibration model.",
    )

    rs1, rs2, rs3, rs4 = st.columns(4)
    mass_m = rs1.slider("Mass m (kg)", 50.0, 1500.0, key="ind_res_m", help="Effective oscillating mass in kilograms.")
    damp_c = rs2.slider("Damping c (N·s/m)", 0.0, 8000.0, key="ind_res_c", help="Shock absorber / structural damping resistance.")
    stiff_k = rs3.slider("Stiffness k (N/m)", 1000.0, 100000.0, key="ind_res_k", help="Spring or deck stiffness constant.")
    force_f0 = rs4.slider("Excitation F₀ (N)", 100.0, 5000.0, key="ind_res_f0", help="Peak external cyclic force amplitude.")

    if not st.session_state.get("ind_res_run", False):
        st.info("Resonance inputs reset. Click **Load Beginner Example** or **Run Calculation**.")
        return

    try:
        wn_est = math.sqrt(stiff_k / mass_m)
        res_sim = simulate_resonance(mass_m, damp_c, stiff_k, force_f0, (0.1, max(35.0, 2.5 * wn_est)))
        pk = res_sim["peak_amplitude"]
        res_hz = res_sim["resonant_freq_rad"] / (2.0 * math.pi) if res_sim["resonant_freq_rad"] > 0 else res_sim["natural_freq_hz"]

        rm1, rm2, rm3, rm4 = st.columns(4)
        rm1.metric("ωₙ (Hz)", f"{res_sim['natural_freq_hz']:.2f} Hz")
        rm2.metric("Damping ζ", f"{res_sim['damping_ratio']:.3f}")
        rm3.metric("Regime", res_sim["damping_regime"])
        rm4.metric("Peak Amp", f"{pk * 1000:.1f} mm" if math.isfinite(pk) else "∞")

        fr_df = res_sim["freq_response_df"].copy()
        fr_df["Frequency (Hz)"] = fr_df["Frequency (rad/s)"] / (2.0 * math.pi)
        tm_df = res_sim["time_response_df"]

        col_fr, col_tm = st.columns(2)
        with col_fr:
            fig_fr = go.Figure()
            fig_fr.add_trace(go.Scatter(x=fr_df["Frequency (Hz)"], y=fr_df["Amplitude"] * 1000.0, mode="lines", line=dict(color="#3B82F6", width=2.5), name="Amplitude (mm)"))
            fig_fr.add_vline(x=res_sim["natural_freq_hz"], line_dash="dash", line_color="#EF4444", annotation_text=f"fₙ={res_sim['natural_freq_hz']:.2f} Hz")
            _apply_plot_theme(fig_fr, "Amplitude Response vs. Frequency (Hz)", "Frequency (Hz)", "Amplitude (mm)", is_dark)
            st.plotly_chart(fig_fr, use_container_width=True)
        with col_tm:
            fig_tm = go.Figure()
            fig_tm.add_trace(go.Scatter(x=tm_df["Time (s)"], y=tm_df["Displacement (m)"] * 1000.0, mode="lines", line=dict(color="#10B981", width=2.2), name="x(t) (mm)"))
            _apply_plot_theme(fig_tm, "Time-Domain Displacement", "Time (s)", "Displacement (mm)", is_dark)
            st.plotly_chart(fig_tm, use_container_width=True)

        _download_csv(fr_df, "structural_resonance_response.csv", key="dl_ind_res_csv")
        if res_sim["damping_ratio"] < 0.2:
            st.warning(f"**Plain-English Summary:** Low damping (ζ = {res_sim['damping_ratio']:.3f}, {res_sim['damping_regime']}) creates a sharp resonance peak near {res_hz:.2f} Hz—increase damping c to protect the structure.")
        else:
            st.success(f"**Plain-English Summary:** The {res_sim['damping_regime']} system (ζ = {res_sim['damping_ratio']:.3f}) resonates around {res_sim['natural_freq_hz']:.2f} Hz with peak displacement limited to {pk * 1000:.1f} mm.")
        with st.expander("View Step-by-Step Derivation"):
            st.markdown(res_sim["message"])
            st.latex(r"f_n = \frac{1}{2\pi}\sqrt{\frac{k}{m}}, \quad \zeta = \frac{c}{2\sqrt{mk}}")
    except Exception as exc:
        st.error(f"Resonance Error: {exc}")


def _render_industry_tab4_quality_profiler() -> None:
    _how_to_use_box(
        "Sensor Signal & Quality Profiler",
        "Pick an industrial preset (CNC Tolerance Logs or IoT Air Quality) or upload your own CSV file.",
        "Edit individual sensor readings in the left table and set your Lower/Upper Spec Limits (LSL & USL).",
        "Click Run Calculation to see Cp/Cpk capability and red diamond markers for IQR anomalies.",
    )

    st.subheader("Sensor Signal & Quality Capability Profiler (SPC & IQR)")
    vals_init, lsl_init, usl_init = _sample_spc_dataset("CNC Tolerance Logs (mm)")
    st.session_state.setdefault("ind_spc_df", pd.DataFrame({"Reading": vals_init}))
    st.session_state.setdefault("ind_spc_lsl", lsl_init)
    st.session_state.setdefault("ind_spc_usl", usl_init)
    st.session_state.setdefault("ind_spc_run", True)

    def _apply_spc(name: str) -> None:
        if name != "Custom CSV Upload":
            vals, lsl_v, usl_v = _sample_spc_dataset(name)
            st.session_state["ind_spc_df"] = pd.DataFrame({"Reading": vals})
            st.session_state["ind_spc_lsl"] = lsl_v
            st.session_state["ind_spc_usl"] = usl_v
            st.session_state.pop("ind_spc_editor", None)

    action_spc = _tool_action_bar("ind_spc")
    if action_spc == "example":
        chosen = st.session_state.get("ind_spc_preset", "CNC Tolerance Logs (mm)")
        _apply_spc("CNC Tolerance Logs (mm)" if chosen == "Custom CSV Upload" else chosen)
        st.session_state["ind_spc_run"] = True
    elif action_spc == "run":
        st.session_state["ind_spc_run"] = True
    elif action_spc == "clear":
        st.session_state["ind_spc_df"] = pd.DataFrame({"Reading": [0.0, 0.0, 0.0]})
        st.session_state.pop("ind_spc_editor", None)
        st.session_state["ind_spc_run"] = False

    qc1, qc2, qc3, qc4 = st.columns([1.4, 1.4, 0.9, 0.9])
    qc1.selectbox(
        "Industrial Preset",
        ["CNC Tolerance Logs (mm)", "IoT Air Quality (PPM)", "Custom CSV Upload"],
        key="ind_spc_preset",
        on_change=lambda: _apply_spc(st.session_state["ind_spc_preset"]),
        help="Load CNC part tolerances or IoT air quality readings.",
    )
    spc_csv = qc2.file_uploader("Upload Sensor CSV", type=["csv"], key="ind_spc_upload", help="Optional: upload your own numeric sensor CSV.")
    lsl_val = qc3.number_input("LSL", key="ind_spc_lsl", format="%.4f", help="Lower Specification Limit allowed by engineering.")
    usl_val = qc4.number_input("USL", key="ind_spc_usl", format="%.4f", help="Upper Specification Limit allowed by engineering.")

    col_tbl_in, col_charts = st.columns([0.9, 2.1])
    with col_tbl_in:
        st.caption("**Sensor Readings** — click `+` at bottom to add rows:")
        edited_spc_df = st.data_editor(
            st.session_state["ind_spc_df"],
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="ind_spc_editor",
        )

    if spc_csv is not None:
        up_df = pd.read_csv(spc_csv).select_dtypes(include=[np.number])
        if not up_df.empty:
            col_choice = st.selectbox("Numeric CSV Column", list(up_df.columns), key="ind_spc_col")
            data_vals = up_df[col_choice].dropna().to_numpy(dtype=float)
            st.session_state["ind_spc_run"] = True
        else:
            st.error("Uploaded CSV contains no numeric columns.")
            return
    else:
        data_vals = pd.to_numeric(edited_spc_df["Reading"], errors="coerce").dropna().to_numpy(dtype=float)

    if not st.session_state.get("ind_spc_run", False) or data_vals.size == 0:
        with col_charts:
            st.info("Inputs reset. Edit readings or click **Load Beginner Example** and **Run Calculation**.")
        return

    try:
        st_res = analyze_statistics(data_vals, lsl=float(lsl_val), usl=float(usl_val))
        cp_str = f"{st_res['cp']:.2f}" if st_res["cp"] is not None else "N/A"
        cpk_str = f"{st_res['cpk']:.2f}" if st_res["cpk"] is not None else "N/A"

        with col_charts:
            sm1, sm2, sm3, sm4, sm5 = st.columns(5)
            sm1.metric("Mean", f"{st_res['mean']:.4g}")
            sm2.metric("Std Dev", f"{st_res['std_sample']:.4g}")
            sm3.metric("Cp", cp_str)
            sm4.metric("Cpk", cpk_str)
            sm5.metric("Outliers", str(len(st_res["outliers"])))

            idx_arr = np.arange(1, len(data_vals) + 1)
            outlier_set = set(st_res["outlier_indices"])
            inlier_mask = np.array([i not in outlier_set for i in range(len(data_vals))])
            out_mask = ~inlier_mask

            c_left, c_right = st.columns(2)
            with c_left:
                fig_ctrl = go.Figure()
                fig_ctrl.add_trace(go.Scatter(x=idx_arr, y=data_vals, mode="lines", line=dict(color="#60A5FA", width=1.5), name="Signal"))
                fig_ctrl.add_trace(go.Scatter(x=idx_arr[inlier_mask], y=data_vals[inlier_mask], mode="markers", marker=dict(color="#3B82F6", size=6), name="In-Control"))
                if np.any(out_mask):
                    fig_ctrl.add_trace(go.Scatter(x=idx_arr[out_mask], y=data_vals[out_mask], mode="markers", marker=dict(color="#EF4444", size=10, symbol="diamond"), name="IQR Anomaly"))
                fig_ctrl.add_hline(y=st_res["mean"], line_color="#10B981", annotation_text="Mean")
                fig_ctrl.add_hline(y=st_res["usl"], line_dash="dash", line_color="#EF4444", annotation_text="USL")
                fig_ctrl.add_hline(y=st_res["lsl"], line_dash="dash", line_color="#EF4444", annotation_text="LSL")
                _apply_plot_theme(fig_ctrl, "Outlier Control Chart", "Sample Index", "Measurement", is_dark)
                st.plotly_chart(fig_ctrl, use_container_width=True)

            with c_right:
                fig_st = make_subplots(rows=2, cols=1, row_heights=[0.32, 0.68], shared_xaxes=True, vertical_spacing=0.08)
                fig_st.add_trace(go.Box(x=data_vals, name="IQR Box", marker_color="#EF4444", line_color="#3B82F6", boxpoints="outliers"), row=1, col=1)
                fig_st.add_trace(go.Histogram(x=data_vals, name="Histogram", marker_color="#3B82F6", opacity=0.82), row=2, col=1)
                _apply_plot_theme(fig_st, "Distribution & IQR Box Plot", "Measurement", "Count", is_dark)
                fig_st.update_layout(showlegend=False)
                st.plotly_chart(fig_st, use_container_width=True)

        st.dataframe(st_res["summary_df"], use_container_width=True, hide_index=True)
        _download_csv(st_res["summary_df"], "quality_spc_profile.csv", key="dl_ind_spc_csv")

        cpk_val = st_res["cpk"]
        if cpk_val is not None and cpk_val >= 1.33:
            st.success(f"**Plain-English Summary:** Process is Six-Sigma capable (Cpk = {cpk_val:.2f} ≥ 1.33) with {len(st_res['outliers'])} IQR outlier(s) and {st_res['defect_rate_pct']:.1f}% defects.")
        elif cpk_val is not None:
            st.warning(f"**Plain-English Summary:** Capability is below the 1.33 target (Cpk = {cpk_val:.2f}) with {len(st_res['outliers'])} IQR outlier(s) and {st_res['defect_rate_pct']:.1f}% out-of-spec readings.")
        else:
            st.info(f"**Plain-English Summary:** Analyzed {st_res['count']} readings and detected {len(st_res['outliers'])} IQR anomaly point(s).")

        with st.expander("View Step-by-Step Derivation"):
            st.latex(r"C_p = \frac{\text{USL} - \text{LSL}}{6s}, \quad C_{pk} = \min\!\left(\frac{\text{USL} - \bar{x}}{3s}, \frac{\bar{x} - \text{LSL}}{3s}\right)")
            st.markdown(f"- **IQR Fences:** `[{st_res['lower_fence']:.4g}, {st_res['upper_fence']:.4g}]`")
    except Exception as exc:
        st.error(f"Quality Profiler Error: {exc}")


# ---------------------------------------------------------------------------
# ACADEMIC MATH MODE TABS
# ---------------------------------------------------------------------------
def _render_academic_tab1_linear_algebra() -> None:
    _how_to_use_box(
        "Linear Systems & Eigen",
        "Choose a 2x2, 3x3, or 4x4 matrix preset from the dropdown menu.",
        "Double-click any cell in the spreadsheet grid to edit numbers directly—no brackets or commas needed.",
        "Click Run Calculation to see eigenvalues, eigenvectors, 2D/3D plots, and step-by-step derivations.",
    )

    st.subheader("1. Eigenvalues & Eigenvectors")
    eig_presets = {
        "2x2 Diagonalizable": [[4.0, 1.0], [2.0, 3.0]],
        "3x3 Symmetric": [[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]],
        "4x4 Tridiagonal": [[6.0, -2.0, 0.0, 0.0], [-2.0, 5.0, -2.0, 0.0], [0.0, -2.0, 5.0, -2.0], [0.0, 0.0, -2.0, 4.0]],
    }
    st.session_state.setdefault("acad_eig_df", _matrix_to_df(eig_presets["2x2 Diagonalizable"]))
    st.session_state.setdefault("acad_eig_run", True)

    act_eig = _tool_action_bar("acad_eig")
    if act_eig == "example":
        p_name = st.session_state.get("acad_eig_preset", "2x2 Diagonalizable")
        st.session_state["acad_eig_df"] = _matrix_to_df(eig_presets[p_name])
        st.session_state.pop("acad_eig_editor", None)
        st.session_state["acad_eig_run"] = True
    elif act_eig == "run":
        st.session_state["acad_eig_run"] = True
    elif act_eig == "clear":
        n_cur = len(st.session_state["acad_eig_df"])
        st.session_state["acad_eig_df"] = _matrix_to_df(np.zeros((n_cur, n_cur)).tolist())
        st.session_state.pop("acad_eig_editor", None)
        st.session_state["acad_eig_run"] = False

    eig_preset = st.selectbox(
        "Matrix Size & Preset",
        list(eig_presets.keys()),
        key="acad_eig_preset",
        help="Choose a 2x2, 3x3 (exact symbolic SymPy), or 4x4 (numerical NumPy) matrix.",
    )
    if st.session_state.get("acad_eig_last") != eig_preset:
        st.session_state["acad_eig_df"] = _matrix_to_df(eig_presets[eig_preset])
        st.session_state["acad_eig_last"] = eig_preset
        st.session_state.pop("acad_eig_editor", None)
        st.session_state["acad_eig_run"] = True

    st.caption("**Matrix A** — double-click any cell to edit entries:")
    edited_eig = st.data_editor(
        st.session_state["acad_eig_df"],
        use_container_width=True,
        key="acad_eig_editor",
    )

    if st.session_state.get("acad_eig_run", False):
        try:
            res = solve_eigen(_df_to_matrix(edited_eig))
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Method", res["mode"].title())
            m2.metric("Det(A)", f"{res['determinant']:.6g}")
            m3.metric("Trace", f"{res['trace']:.6g}")
            m4.metric("Rank", str(res["rank"]))

            st.latex(rf"P(\lambda) = {res['characteristic_polynomial_latex']}")
            eigen_df = pd.DataFrame(
                [
                    {
                        "Mode": idx,
                        "Eigenvalue": pair["eigenvalue_display"],
                        "Multiplicity": pair["multiplicity"],
                        "Eigenvectors (LaTeX)": ", ".join(pair["eigenvectors_latex"]),
                    }
                    for idx, pair in enumerate(res["eigenpairs"], start=1)
                ]
            )

            col_tbl, col_plt = st.columns([1.1, 1.2])
            with col_tbl:
                st.dataframe(eigen_df, use_container_width=True, hide_index=True)
                _download_csv(eigen_df, "eigen_results.csv", key="dl_eigen_csv")
            with col_plt:
                dim = res["shape"][0]
                fig_eig = go.Figure()
                palette = ["#3B82F6", "#10B981", "#F59E0B", "#EF4444"]
                if dim == 2:
                    theta = np.linspace(0, 2 * np.pi, 100)
                    fig_eig.add_trace(go.Scatter(x=np.cos(theta), y=np.sin(theta), mode="lines", line=dict(color="#94A3B8", dash="dot"), name="Unit Circle"))
                    for idx, vec in enumerate(res["eigenvectors_numeric"]):
                        vx, vy = float(np.real(vec[0])), float(np.real(vec[1]))
                        norm = math.hypot(vx, vy) or 1.0
                        fig_eig.add_trace(go.Scatter(x=[0, vx / norm], y=[0, vy / norm], mode="lines+markers", line=dict(width=3, color=palette[idx % len(palette)]), marker=dict(size=8), name=f"v{idx + 1} (λ={_fmt_num_complex(res['eigenvalues_numeric'][idx])})"))
                    _apply_plot_theme(fig_eig, "Normalized Eigenvectors (2D)", "x", "y", is_dark)
                    fig_eig.update_yaxes(scaleanchor="x", scaleratio=1)
                else:
                    for idx, vec in enumerate(res["eigenvectors_numeric"][:4]):
                        coords = [float(np.real(c)) for c in vec[:3]]
                        norm = math.sqrt(sum(c * c for c in coords)) or 1.0
                        coords = [c / norm for c in coords]
                        fig_eig.add_trace(go.Scatter3d(x=[0, coords[0]], y=[0, coords[1]], z=[0, coords[2]], mode="lines+markers", line=dict(width=5, color=palette[idx % len(palette)]), marker=dict(size=4), name=f"v{idx + 1}"))
                    _apply_plot_theme(fig_eig, "Normalized Eigenvector Directions (3D)", "e1", "e2", is_dark, is_3d=True)
                    fig_eig.update_layout(scene=dict(xaxis_title="e1", yaxis_title="e2", zaxis_title="e3"))
                st.plotly_chart(fig_eig, use_container_width=True)

            inv_txt = "invertible (full rank)" if abs(res["determinant"]) > 1e-10 else "singular (det ≈ 0)"
            st.success(f"**Plain-English Summary:** Matrix A is {inv_txt} with {len(res['eigenpairs'])} eigenvalue group(s) solved via {res['mode']} decomposition.")
            with st.expander("View Step-by-Step Derivation"):
                for step in res["steps"]:
                    st.markdown(step)
        except Exception as exc:
            st.error(f"Eigenvalue Error: {exc}")
    else:
        st.info("Matrix cleared. Edit cells or click **Load Beginner Example**.")

    st.divider()

    st.subheader("2. Jacobi & Gauss-Seidel Iterative Linear Solver (Ax = b)")
    iter_presets = {
        "3x3 Diagonally Dominant": ([[10.0, -1.0, 2.0], [-1.0, 11.0, -1.0], [2.0, -1.0, 10.0]], [6.0, 25.0, -11.0]),
        "4x4 Symmetric Positive": ([[10.0, -2.0, -3.0, 0.0], [-2.0, 9.0, -2.0, -3.0], [-3.0, -2.0, 11.0, -2.0], [0.0, -3.0, -2.0, 8.0]], [1.2, -0.5, 0.8, -0.4]),
    }
    st.session_state.setdefault("acad_iter_A_df", _matrix_to_df(iter_presets["3x3 Diagonally Dominant"][0]))
    st.session_state.setdefault("acad_iter_b_df", _vector_to_df(iter_presets["3x3 Diagonally Dominant"][1]))
    st.session_state.setdefault("acad_iter_run", True)

    act_iter = _tool_action_bar("acad_iter")
    if act_iter == "example":
        p_it = st.session_state.get("acad_iter_preset", "3x3 Diagonally Dominant")
        st.session_state["acad_iter_A_df"] = _matrix_to_df(iter_presets[p_it][0])
        st.session_state["acad_iter_b_df"] = _vector_to_df(iter_presets[p_it][1])
        st.session_state.pop("acad_iter_A_ed", None)
        st.session_state.pop("acad_iter_b_ed", None)
        st.session_state["acad_iter_run"] = True
    elif act_iter == "run":
        st.session_state["acad_iter_run"] = True
    elif act_iter == "clear":
        n_it = len(st.session_state["acad_iter_A_df"])
        st.session_state["acad_iter_A_df"] = _matrix_to_df(np.eye(n_it).tolist())
        st.session_state["acad_iter_b_df"] = _vector_to_df([0.0] * n_it)
        st.session_state.pop("acad_iter_A_ed", None)
        st.session_state.pop("acad_iter_b_ed", None)
        st.session_state["acad_iter_run"] = False

    ic1, ic2, ic3, ic4 = st.columns(4)
    it_preset = ic1.selectbox("System Preset", list(iter_presets.keys()), key="acad_iter_preset", help="Pick a pre-built diagonally dominant system.")
    if st.session_state.get("acad_iter_last") != it_preset:
        st.session_state["acad_iter_A_df"] = _matrix_to_df(iter_presets[it_preset][0])
        st.session_state["acad_iter_b_df"] = _vector_to_df(iter_presets[it_preset][1])
        st.session_state["acad_iter_last"] = it_preset
        st.session_state.pop("acad_iter_A_ed", None)
        st.session_state.pop("acad_iter_b_ed", None)
        st.session_state["acad_iter_run"] = True

    iter_method = ic2.selectbox("Method", ["gauss_seidel", "jacobi"], key="iter_method", help="Gauss-Seidel uses latest updates immediately; Jacobi updates in parallel.")
    iter_tol = ic3.number_input("Tolerance", min_value=1e-12, max_value=1e-1, value=1e-6, format="%.1e", key="iter_tol", help="Stop when relative change falls below this threshold.")
    max_iter = ic4.number_input("Max Iter", min_value=1, max_value=500, value=100, key="iter_max", help="Maximum allowed iteration steps.")

    col_a, col_b = st.columns([2.0, 1.0])
    with col_a:
        st.caption("**Coefficient Matrix A** — double-click cells to edit:")
        edited_A = st.data_editor(st.session_state["acad_iter_A_df"], use_container_width=True, key="acad_iter_A_ed")
    with col_b:
        st.caption("**Right-Hand Vector b** — double-click cells to edit:")
        edited_b = st.data_editor(st.session_state["acad_iter_b_df"], use_container_width=True, key="acad_iter_b_ed")

    if st.session_state.get("acad_iter_run", False):
        try:
            res_sys = solve_iterative_system(_df_to_matrix(edited_A), _df_to_vector(edited_b), method=iter_method, tol=iter_tol, max_iter=int(max_iter))
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Status", "Converged" if res_sys["converged"] else "Not Converged")
            s2.metric("Iter", str(res_sys["iterations"]))
            s3.metric("ρ(T)", f"{res_sys['spectral_radius']:.5f}")
            s4.metric("Residual", f"{res_sys['residual_norm']:.2e}")

            iter_df = res_sys["iterations_df"]
            if not iter_df.empty:
                c_left, c_right = st.columns([1.1, 1.2])
                with c_left:
                    st.dataframe(iter_df, use_container_width=True, hide_index=True)
                    _download_csv(iter_df, "iterative_solver_history.csv", key="dl_iter_csv")
                with c_right:
                    fig_conv = go.Figure()
                    for col in [c for c in iter_df.columns if c.startswith("x_")]:
                        fig_conv.add_trace(go.Scatter(x=iter_df["Iteration"], y=iter_df[col], mode="lines+markers", name=col))
                    _apply_plot_theme(fig_conv, "Convergence Trajectory", "Iteration k", "Value", is_dark)
                    st.plotly_chart(fig_conv, use_container_width=True)

            if res_sys["converged"]:
                st.success(f"**Plain-English Summary:** Solution converged in {res_sys['iterations']} steps because spectral radius ρ(T) = {res_sys['spectral_radius']:.4f} < 1.")
            else:
                st.warning(f"**Plain-English Summary:** {res_sys['message']}")
            with st.expander("View Step-by-Step Derivation"):
                st.markdown(f"- **Spectral Radius:** $\\rho(T) = {res_sys['spectral_radius']:.6f}$")
                st.dataframe(pd.DataFrame(res_sys["diagonal_dominance_report"]), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Linear System Error: {exc}")
    else:
        st.info("System reset. Click **Load Beginner Example** or **Run Calculation**.")

    st.divider()
    st.subheader("3. PCA Dimensionality Reduction")
    _render_pca_tool("acad", "Academic Multivariate")


def _render_academic_tab2_root_finance() -> None:
    _how_to_use_box(
        "Root Finding & Finance",
        "Pick an Equation or Inequality preset from the dropdown, or select 'Custom' to tap symbol buttons and see a live textbook preview.",
        "Adjust initial guess x₀ / bracket [a, b] or edit cash flows in the financial table below.",
        "Click Run Calculation to see where f(x) crosses zero, solution intervals, and IRR %.",
    )

    st.subheader("1. Numerical Root Finding (Bisection & Newton-Raphson)")
    root_presets = {
        "Cubic Polynomial: x^3 - 2*x - 5": ("x^3 - 2*x - 5", 2.0, 2.0, 3.0),
        "Dottie Number: cos(x) - x": ("cos(x) - x", 0.5, 0.0, 1.0),
        "Exponential Equilibrium: exp(-x) - x": ("exp(-x) - x", 0.5, 0.0, 1.0),
        "Custom Equation": ("x^2 - 2", 1.5, 1.0, 2.0),
    }
    st.session_state.setdefault("root_expr", "x^3 - 2*x - 5")
    st.session_state.setdefault("root_x0", 2.0)
    st.session_state.setdefault("root_a", 2.0)
    st.session_state.setdefault("root_b", 3.0)
    st.session_state.setdefault("root_run", True)

    act_rt = _tool_action_bar("acad_root")
    if act_rt == "example":
        st.session_state["root_preset"] = "Cubic Polynomial: x^3 - 2*x - 5"
        st.session_state["root_expr"] = "x^3 - 2*x - 5"
        st.session_state["root_x0"] = 2.0
        st.session_state["root_a"] = 2.0
        st.session_state["root_b"] = 3.0
        st.session_state["root_run"] = True
    elif act_rt == "run":
        st.session_state["root_run"] = True
    elif act_rt == "clear":
        st.session_state["root_x0"] = 0.0
        st.session_state["root_a"] = 0.0
        st.session_state["root_b"] = 1.0
        st.session_state["root_run"] = False

    rc1, rc2 = st.columns([2.2, 1.0])
    r_preset = rc1.selectbox("Equation Preset", list(root_presets.keys()), key="root_preset", help="Pick a benchmark equation or select Custom Equation to build your own.")
    root_method = rc2.selectbox("Method", ["newton", "bisection"], key="root_method", help="Newton uses tangent slopes (faster); Bisection halves an interval (guaranteed).")

    if st.session_state.get("root_last_preset") != r_preset:
        ex, rx0, ra, rb = root_presets[r_preset]
        st.session_state["root_expr"] = ex
        st.session_state["root_x0"] = rx0
        st.session_state["root_a"] = ra
        st.session_state["root_b"] = rb
        st.session_state["root_last_preset"] = r_preset
        st.session_state["root_run"] = True

    if r_preset == "Custom Equation":
        expr_str = _equation_builder_and_preview(
            "root_expr",
            "Type f(x) = 0",
            [("+ x^2", "x^2"), ("+ x^3", "x^3"), ("+ sin(x)", "sin(x)"), ("+ cos(x)", "cos(x)"), ("+ exp(-x)", "exp(-x)"), ("Clear", "")],
            "Enter any function of x (e.g., x^3 - 2*x - 5).",
            preview_prefix="f(x) = ",
            preview_suffix=" = 0",
        )
    else:
        expr_str = st.session_state["root_expr"]
        st.latex(rf"f(x) = {sp.latex(sp.sympify(expr_str.replace('^', '**')))} = 0")

    p1, p2, p3, p4, p5 = st.columns(5)
    x0 = p1.number_input("Initial x₀", key="root_x0", format="%.4f", help="Starting guess for Newton-Raphson.")
    a_val = p2.number_input("Bracket a", key="root_a", format="%.4f", help="Left endpoint for Bisection (f(a) opposite sign to f(b)).")
    b_val = p3.number_input("Bracket b", key="root_b", format="%.4f", help="Right endpoint for Bisection.")
    root_tol = p4.number_input("Tolerance", min_value=1e-12, max_value=1e-1, value=1e-6, format="%.1e", key="root_tol", help="Stopping accuracy.")
    root_max_iter = p5.number_input("Max Iter", min_value=1, max_value=200, value=50, key="root_max_iter", help="Maximum iteration count.")

    if st.session_state.get("root_run", False):
        try:
            root_res = solve_root(expr_str, method=root_method, x0=float(x0), a=float(a_val), b=float(b_val), tol=float(root_tol), max_iter=int(root_max_iter))
            m1, m2, m3 = st.columns(3)
            m1.metric("Root x*", f"{root_res['root']:.8g}" if root_res["root"] is not None else "N/A")
            m2.metric("f(x*)", f"{root_res['f_at_root']:.2e}" if root_res["f_at_root"] is not None else "N/A")
            m3.metric("Iter", str(root_res["iterations"]))

            col_tbl, col_plt = st.columns([1.05, 1.25])
            iter_df = root_res["iterations_df"]
            with col_tbl:
                st.dataframe(iter_df, use_container_width=True, hide_index=True)
                _download_csv(iter_df, "root_finding_iterations.csv", key="dl_root_csv")
            with col_plt:
                parsed_expr, x_sym = _parse_single_var_expr(expr_str)
                f_plot = sp.lambdify(x_sym, parsed_expr, modules=["numpy"])
                center = root_res["root"] if root_res["root"] is not None else float(x0)
                xs = np.linspace(min(float(a_val), center - 2.0), max(float(b_val), center + 2.0), 300)
                ys = np.broadcast_to(np.asarray(np.real(f_plot(xs)), dtype=float), xs.shape)
                fig_root = go.Figure()
                fig_root.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#3B82F6", width=2.5), name="f(x)"))
                fig_root.add_hline(y=0, line_color="#64748B", line_width=1)
                if root_method == "bisection":
                    fig_root.add_vline(x=float(a_val), line_dash="dash", line_color="#10B981", annotation_text="a")
                    fig_root.add_vline(x=float(b_val), line_dash="dash", line_color="#10B981", annotation_text="b")
                elif not iter_df.empty:
                    df_plot = sp.lambdify(x_sym, sp.diff(parsed_expr, x_sym), modules=["numpy"])
                    fx0 = float(np.real(f_plot(float(x0))))
                    dfx0 = float(np.real(df_plot(float(x0))))
                    tx = np.linspace(float(x0) - 1.5, float(x0) + 1.5, 50)
                    fig_root.add_trace(go.Scatter(x=tx, y=fx0 + dfx0 * (tx - float(x0)), mode="lines", line=dict(color="#F59E0B", dash="dash"), name="Tangent x₀"))
                if root_res["root"] is not None:
                    fig_root.add_trace(go.Scatter(x=[root_res["root"]], y=[root_res["f_at_root"]], mode="markers", marker=dict(size=10, color="#EF4444"), name="Root x*"))
                _apply_plot_theme(fig_root, "Function Curve & Root Localization", "x", "f(x)", is_dark)
                st.plotly_chart(fig_root, use_container_width=True)

            if root_res["converged"]:
                st.success(f"**Plain-English Summary:** Found where f(x) crosses zero at x* ≈ {root_res['root']:.6g} in {root_res['iterations']} iterations.")
            else:
                st.warning(f"**Plain-English Summary:** {root_res['message']}")
            with st.expander("View Step-by-Step Derivation"):
                st.latex(rf"f(x) = {root_res['expr_latex']}, \quad f'(x) = {root_res['derivative_latex']}")
        except Exception as exc:
            st.error(f"Root Finding Error: {exc}")
    else:
        st.info("Inputs reset. Click **Load Beginner Example** or **Run Calculation**.")

    st.divider()

    st.subheader("2. Symbolic Inequality Solver")
    ineq_presets = {
        "Quadratic Outside Interval: x^2 - 4 >= 0": "x^2 - 4 >= 0",
        "Quadratic Bounded Interval: x^2 - 5x + 6 <= 0": "x^2 - 5x + 6 <= 0",
        "Double-Bounded Linear: 1 < 2x + 3 <= 7": "1 < 2x + 3 <= 7",
        "Rational Inequality: (x - 1)/(x + 2) > 0": "(x - 1)/(x + 2) > 0",
        "Custom Inequality": "x^2 - 9 < 0",
    }
    st.session_state.setdefault("ineq_input", "x^2 - 4 >= 0")
    st.session_state.setdefault("ineq_run", True)

    act_iq = _tool_action_bar("acad_ineq")
    if act_iq == "example":
        st.session_state["ineq_preset"] = "Quadratic Outside Interval: x^2 - 4 >= 0"
        st.session_state["ineq_input"] = "x^2 - 4 >= 0"
        st.session_state["ineq_run"] = True
    elif act_iq == "run":
        st.session_state["ineq_run"] = True
    elif act_iq == "clear":
        st.session_state["ineq_run"] = False

    iq_preset = st.selectbox("Inequality Preset", list(ineq_presets.keys()), key="ineq_preset", help="Pick an algebraic/rational inequality or choose Custom Inequality.")
    if st.session_state.get("ineq_last") != iq_preset:
        st.session_state["ineq_input"] = ineq_presets[iq_preset]
        st.session_state["ineq_last"] = iq_preset
        st.session_state["ineq_run"] = True

    if iq_preset == "Custom Inequality":
        ineq_str = _equation_builder_and_preview(
            "ineq_input",
            "Type Custom Inequality",
            [("x^2", "x^2"), (" >= 0", " >= 0"), (" <= 0", " <= 0"), (" > 0", " > 0"), (" < 0", " < 0")],
            "Supports <, <=, >, >= and double-bounded inequalities like 1 < 2*x + 3 <= 7.",
        )
    else:
        ineq_str = st.session_state["ineq_input"]

    if st.session_state.get("ineq_run", False):
        try:
            ineq_res = solve_inequality(ineq_str)
            st.markdown(f"**Interval Solution:** `{ineq_res['interval_notation']}`")
            st.latex(ineq_res["set_latex"])

            fig_nl = go.Figure()
            intervals = ineq_res["intervals"]
            finite_pts = [v for iv in intervals for v in (iv["start"], iv["end"]) if math.isfinite(v)]
            lo = min(finite_pts) - 3.0 if finite_pts else -5.0
            hi = max(finite_pts) + 3.0 if finite_pts else 5.0
            fig_nl.add_trace(go.Scatter(x=[lo, hi], y=[0, 0], mode="lines", line=dict(color="#94A3B8", width=3), showlegend=False))
            for idx, iv in enumerate(intervals):
                x_s = lo if not math.isfinite(iv["start"]) else iv["start"]
                x_e = hi if not math.isfinite(iv["end"]) else iv["end"]
                fig_nl.add_trace(go.Scatter(x=[x_s, x_e], y=[0, 0], mode="lines", line=dict(color="#3B82F6", width=7), name=f"Interval {idx + 1}"))
                for bound_val, is_open in ((iv["start"], iv["left_open"]), (iv["end"], iv["right_open"])):
                    if math.isfinite(bound_val):
                        fig_nl.add_trace(go.Scatter(x=[bound_val], y=[0], mode="markers", marker=dict(size=11, color="#1E293B" if (is_open and is_dark) else ("#FFFFFF" if is_open else "#3B82F6"), line=dict(color="#3B82F6", width=2.5)), showlegend=False))
            _apply_plot_theme(fig_nl, "Solution Interval Number Line", "x", "", is_dark)
            fig_nl.update_yaxes(visible=False, range=[-0.6, 0.6])
            fig_nl.update_layout(height=230)
            st.plotly_chart(fig_nl, use_container_width=True)

            ineq_df = pd.DataFrame(intervals) if intervals else pd.DataFrame([{"type": "empty", "start": None, "end": None}])
            _download_csv(ineq_df, "inequality_intervals.csv", key="dl_ineq_csv")
            st.success(f"**Plain-English Summary:** Every real number x inside `{ineq_res['interval_notation']}` satisfies the inequality.")
            with st.expander("View Step-by-Step Derivation"):
                st.latex(rf"\text{{Parsed: }} {ineq_res['input_latex']} \implies {ineq_res['relational_latex']}")
        except Exception as exc:
            st.error(f"Inequality Error: {exc}")
    else:
        st.info("Inequality paused. Click **Load Beginner Example** or **Run Calculation**.")

    st.divider()

    col_irr, col_iv = st.columns(2)
    with col_irr:
        st.subheader("3. Project IRR (₹)")
        st.session_state.setdefault("acad_cf_df", pd.DataFrame({"Year": [0, 1, 2, 3, 4], "Cash Flow (₹)": [-500000.0, 140000.0, 165000.0, 190000.0, 220000.0]}))
        st.session_state.setdefault("acad_irr_run", True)
        act_irr = _tool_action_bar("acad_irr")
        if act_irr == "example":
            st.session_state["acad_cf_df"] = pd.DataFrame({"Year": [0, 1, 2, 3, 4], "Cash Flow (₹)": [-500000.0, 140000.0, 165000.0, 190000.0, 220000.0]})
            st.session_state.pop("acad_cf_ed", None)
            st.session_state["acad_irr_run"] = True
        elif act_irr == "run":
            st.session_state["acad_irr_run"] = True
        elif act_irr == "clear":
            st.session_state["acad_cf_df"] = pd.DataFrame({"Year": [0, 1, 2], "Cash Flow (₹)": [0.0, 0.0, 0.0]})
            st.session_state.pop("acad_cf_ed", None)
            st.session_state["acad_irr_run"] = False

        edited_acad_cf = st.data_editor(st.session_state["acad_cf_df"], num_rows="dynamic", use_container_width=True, hide_index=True, key="acad_cf_ed")
        if st.session_state.get("acad_irr_run", False):
            try:
                flows = pd.to_numeric(edited_acad_cf["Cash Flow (₹)"], errors="coerce").dropna().to_numpy(dtype=float)
                irr_res = solve_irr(flows)
                im1, im2 = st.columns(2)
                im1.metric("IRR (%)", f"{irr_res['irr_percent']:.2f}%" if irr_res["irr_percent"] is not None else "N/A")
                im2.metric("NPV (₹)", f"₹{irr_res['npv_at_irr']:,.2f}" if irr_res["npv_at_irr"] is not None else "N/A")
                curve_df = irr_res["npv_curve_df"]
                fig_irr = go.Figure()
                fig_irr.add_trace(go.Scatter(x=curve_df["Discount Rate (%)"], y=curve_df["NPV"], mode="lines", line=dict(color="#3B82F6", width=2.5), name="NPV(r)"))
                fig_irr.add_hline(y=0, line_color="#64748B", line_dash="dash")
                if irr_res["irr_percent"] is not None:
                    fig_irr.add_trace(go.Scatter(x=[irr_res["irr_percent"]], y=[0.0], mode="markers", marker=dict(size=10, color="#EF4444"), name="IRR"))
                _apply_plot_theme(fig_irr, "NPV Profile Curve (₹)", "Discount Rate (%)", "NPV (₹)", is_dark)
                st.plotly_chart(fig_irr, use_container_width=True)
                _download_csv(curve_df, "irr_npv_curve.csv", key="dl_irr_csv")
                st.success(f"**Plain-English Summary:** {irr_res['message']}")
                with st.expander("View Step-by-Step Derivation"):
                    st.latex(r"\text{NPV}(r) = \sum_{t=0}^{N-1} \frac{CF_t}{(1 + r)^t} = 0")
            except Exception as exc:
                st.error(f"IRR Error: {exc}")

    with col_iv:
        st.subheader("4. Black-Scholes Implied Vol")
        st.session_state.setdefault("iv_price", 10.45)
        st.session_state.setdefault("iv_S", 100.0)
        st.session_state.setdefault("iv_K", 100.0)
        st.session_state.setdefault("iv_T", 1.0)
        st.session_state.setdefault("iv_r", 0.05)
        st.session_state.setdefault("acad_iv_run", True)

        act_iv = _tool_action_bar("acad_iv")
        if act_iv == "example":
            st.session_state["iv_price"] = 10.45
            st.session_state["iv_S"] = 100.0
            st.session_state["iv_K"] = 100.0
            st.session_state["iv_T"] = 1.0
            st.session_state["iv_r"] = 0.05
            st.session_state["acad_iv_run"] = True
        elif act_iv == "run":
            st.session_state["acad_iv_run"] = True
        elif act_iv == "clear":
            st.session_state["iv_price"] = 1.0
            st.session_state["acad_iv_run"] = False

        ic1, ic2, ic3 = st.columns(3)
        mkt_p = ic1.number_input("Price", min_value=0.01, key="iv_price", format="%.2f", help="Observed option market price.")
        spot_s = ic2.number_input("Spot S", min_value=0.01, key="iv_S", format="%.2f", help="Current underlying asset price.")
        strike_k = ic3.number_input("Strike K", min_value=0.01, key="iv_K", format="%.2f", help="Option strike price.")
        ic4, ic5, ic6 = st.columns(3)
        time_t = ic4.number_input("T (yrs)", min_value=0.01, key="iv_T", format="%.2f", help="Years until expiration.")
        rate_r = ic5.number_input("Rate r", key="iv_r", format="%.4f", help="Annual risk-free interest rate.")
        opt_type = ic6.selectbox("Type", ["call", "put"], key="iv_type", help="Call or Put option.")

        if st.session_state.get("acad_iv_run", False):
            try:
                iv_res = solve_implied_vol(float(mkt_p), float(spot_s), float(strike_k), float(time_t), float(rate_r), opt_type)
                if iv_res["converged"]:
                    vm1, vm2 = st.columns(2)
                    vm1.metric("Implied Vol", f"{iv_res['implied_volatility_percent']:.2f}%")
                    vm2.metric("Model Price", f"{iv_res['bs_price']:.4f}")
                    greeks_df = pd.DataFrame([{"Greek": k.title(), "Value": v} for k, v in iv_res["greeks"].items()])
                    st.dataframe(greeks_df, use_container_width=True, hide_index=True)
                    _download_csv(greeks_df, "black_scholes_greeks.csv", key="dl_iv_csv")
                    st.success(f"**Plain-English Summary:** {iv_res['message']}")
                else:
                    st.warning(f"**Plain-English Summary:** {iv_res['message']}")
                with st.expander("View Step-by-Step Derivation"):
                    st.latex(r"C = S\Phi(d_1) - Ke^{-rT}\Phi(d_2)")
            except Exception as exc:
                st.error(f"Implied Volatility Error: {exc}")


def _render_academic_tab3_odes() -> None:
    _how_to_use_box(
        "Differential Equations",
        "Pick an ODE preset from the dropdown (or select Custom to use the one-tap math symbol bar).",
        "Enter initial conditions y(0), y'(0) and coefficients a, b, c in the number boxes.",
        "View exact symbolic formulas, time response y(t), phase portraits, and sliders at the bottom.",
    )

    st.subheader("1. First-Order Ordinary Differential Equations (SymPy + RK4)")
    ode1_presets = {
        "Linear Decay + Forcing: dy/dt + 2*y = exp(-t)": ("dy/dt + 2*y = exp(-t)", 1.0, 5.0),
        "Separable Growth: dy/dt = 0.5*y": ("dy/dt = 0.5*y", 1.0, 4.0),
        "Exact Differential: (2*t*y + 1)*dt + (t^2 + 2*y)*dy = 0": ("(2*t*y + 1)*dt + (t^2 + 2*y)*dy = 0", 1.0, 3.0),
        "Custom 1st-Order ODE": ("dy/dt = -y + cos(t)", 0.0, 6.0),
    }
    st.session_state.setdefault("ode1_expr", "dy/dt + 2*y = exp(-t)")
    st.session_state.setdefault("ode1_y0", 1.0)
    st.session_state.setdefault("ode1_t1", 5.0)
    st.session_state.setdefault("ode1_run", True)

    act_o1 = _tool_action_bar("acad_ode1")
    if act_o1 == "example":
        st.session_state["ode1_preset"] = "Linear Decay + Forcing: dy/dt + 2*y = exp(-t)"
        st.session_state["ode1_expr"] = "dy/dt + 2*y = exp(-t)"
        st.session_state["ode1_y0"] = 1.0
        st.session_state["ode1_t1"] = 5.0
        st.session_state["ode1_run"] = True
    elif act_o1 == "run":
        st.session_state["ode1_run"] = True
    elif act_o1 == "clear":
        st.session_state["ode1_y0"] = 0.0
        st.session_state["ode1_run"] = False

    o1_preset = st.selectbox("1st-Order ODE Preset", list(ode1_presets.keys()), key="ode1_preset", help="Pick an ODE form or choose Custom 1st-Order ODE.")
    if st.session_state.get("ode1_last") != o1_preset:
        ex, y0d, t1d = ode1_presets[o1_preset]
        st.session_state["ode1_expr"] = ex
        st.session_state["ode1_y0"] = y0d
        st.session_state["ode1_t1"] = t1d
        st.session_state["ode1_last"] = o1_preset
        st.session_state["ode1_run"] = True

    if o1_preset == "Custom 1st-Order ODE":
        ode1_str = _equation_builder_and_preview(
            "ode1_expr",
            "Type Custom 1st-Order ODE",
            [("dy/dt = ", "dy/dt = "), ("-y", "-y"), ("+ exp(-t)", "+ exp(-t)"), ("+ cos(t)", "+ cos(t)"), ("+ sin(t)", "+ sin(t)")],
            "Use dy/dt, y', or M*dt + N*dy = 0.",
        )
    else:
        ode1_str = st.session_state["ode1_expr"]

    op1, op2, op3, op4 = st.columns(4)
    y0_1 = op1.number_input("y(t₀)", key="ode1_y0", format="%.3f", help="Initial value at t₀.")
    t0_1 = op2.number_input("t₀", value=0.0, key="ode1_t0", format="%.2f", help="Start time.")
    t1_1 = op3.number_input("t₁", key="ode1_t1", format="%.2f", help="End time.")
    dt_1 = op4.number_input("RK4 dt", min_value=0.005, max_value=1.0, value=0.05, format="%.3f", key="ode1_dt", help="Step size for 4th-order Runge-Kutta.")

    if st.session_state.get("ode1_run", False):
        try:
            res_ode1 = solve_first_order_ode(ode1_str, float(y0_1), (float(t0_1), float(t1_1)), dt=float(dt_1))
            if res_ode1["analytical_latex"]:
                st.latex(res_ode1["analytical_latex"])
            c_t, c_p = st.columns([1, 1.3])
            with c_t:
                st.dataframe(res_ode1["df"], use_container_width=True, hide_index=True)
                _download_csv(res_ode1["df"], "first_order_ode_rk4.csv", key="dl_ode1_csv")
            with c_p:
                fig_ode1 = go.Figure()
                fig_ode1.add_trace(go.Scatter(x=res_ode1["t"], y=res_ode1["y"], mode="lines", line=dict(color="#3B82F6", width=2.5), name="RK4 y(t)"))
                _apply_plot_theme(fig_ode1, "RK4 Numerical Trajectory", "t", "y(t)", is_dark)
                st.plotly_chart(fig_ode1, use_container_width=True)
            st.success(f"**Plain-English Summary:** Starting at y({t0_1}) = {y0_1}, the solution evolves to y({t1_1}) = {res_ode1['y'][-1]:.4f}.")
            with st.expander("View Step-by-Step Derivation"):
                st.latex(res_ode1["ode_latex"])
                for step in res_ode1["steps"]:
                    st.markdown(step)
        except Exception as exc:
            st.error(f"1st-Order ODE Error: {exc}")

    st.divider()

    st.subheader("2. 2nd & 3rd-Order Linear ODEs & Phase Portraits")
    st.session_state.setdefault("ho_a", 1.0)
    st.session_state.setdefault("ho_b", 0.4)
    st.session_state.setdefault("ho_c", 4.0)
    st.session_state.setdefault("ho_d", 1.0)
    st.session_state.setdefault("ho_y0", 1.0)
    st.session_state.setdefault("ho_dy0", 0.0)
    st.session_state.setdefault("ho_d2y0", 0.0)
    st.session_state.setdefault("ho_run", True)

    act_ho = _tool_action_bar("acad_ho")
    if act_ho == "example":
        st.session_state["ho_order"] = 2
        st.session_state["ho_a"] = 1.0
        st.session_state["ho_b"] = 0.4
        st.session_state["ho_c"] = 4.0
        st.session_state["ho_y0"] = 1.0
        st.session_state["ho_dy0"] = 0.0
        st.session_state["ho_force_preset"] = "2*cos(1.8*t)"
        st.session_state["ho_run"] = True
    elif act_ho == "run":
        st.session_state["ho_run"] = True
    elif act_ho == "clear":
        st.session_state["ho_y0"] = 0.0
        st.session_state["ho_dy0"] = 0.0
        st.session_state["ho_d2y0"] = 0.0
        st.session_state["ho_run"] = False

    hc_top1, hc_top2 = st.columns(2)
    ode_order = hc_top1.selectbox("ODE Order", [2, 3], key="ho_order", help="Choose 2nd-order or 3rd-order linear differential equation.")
    forcing_choice = hc_top2.selectbox(
        "Forcing Function f(t)",
        ["2*cos(1.8*t)", "0", "5*sin(2*t)", "exp(-t)", "Custom Formula"],
        key="ho_force_preset",
        help="Select an external driving force f(t).",
    )
    forcing_str = st.text_input("Custom Forcing f(t)", value="2*cos(1.8*t)", key="ho_force_custom") if forcing_choice == "Custom Formula" else forcing_choice

    cc_cols = st.columns(4 if ode_order == 3 else 3)
    coeff_a = cc_cols[0].number_input("Coeff a (y'')", key="ho_a", format="%.2f", help="Leading coefficient (must be non-zero).")
    coeff_b = cc_cols[1].number_input("Coeff b (y')", key="ho_b", format="%.2f", help="Damping / second coefficient.")
    coeff_c = cc_cols[2].number_input("Coeff c (y)", key="ho_c", format="%.2f", help="Stiffness / third coefficient.")
    coeffs = [coeff_a, coeff_b, coeff_c]
    if ode_order == 3:
        coeff_d = cc_cols[3].number_input("Coeff d", key="ho_d", format="%.2f", help="Constant term coefficient for 3rd order.")
        coeffs.append(coeff_d)

    iv_cols = st.columns(3 if ode_order == 3 else 2)
    iv_y0 = iv_cols[0].number_input("y(0)", key="ho_y0", format="%.2f", help="Initial position/output.")
    iv_dy0 = iv_cols[1].number_input("y'(0)", key="ho_dy0", format="%.2f", help="Initial velocity/slope.")
    ivp = [iv_y0, iv_dy0]
    if ode_order == 3:
        iv_d2y0 = iv_cols[2].number_input("y''(0)", key="ho_d2y0", format="%.2f", help="Initial acceleration.")
        ivp.append(iv_d2y0)

    if st.session_state.get("ho_run", False):
        try:
            ho_res = solve_higher_order_ode(int(ode_order), coeffs, forcing_str, ivp, (0.0, 20.0))
            if ho_res["full_solution_latex"]:
                st.latex(ho_res["full_solution_latex"])

            col_time, col_phase = st.columns(2)
            with col_time:
                fig_ht = go.Figure()
                fig_ht.add_trace(go.Scatter(x=ho_res["t"], y=ho_res["y"], mode="lines", line=dict(color="#3B82F6", width=2.5), name="y(t)"))
                _apply_plot_theme(fig_ht, "Time-Domain Response y(t)", "t", "y(t)", is_dark)
                st.plotly_chart(fig_ht, use_container_width=True)
            with col_phase:
                fig_ph = go.Figure()
                fig_ph.add_trace(go.Scatter(x=ho_res["y"], y=ho_res["dy"], mode="lines", line=dict(color="#10B981", width=2.2), name="Phase Path"))
                fig_ph.add_trace(go.Scatter(x=[ho_res["y"][0]], y=[ho_res["dy"][0]], mode="markers", marker=dict(size=9, color="#EF4444"), name="Start"))
                _apply_plot_theme(fig_ph, "Phase Portrait (y vs y')", "y(t)", "y'(t)", is_dark)
                st.plotly_chart(fig_ph, use_container_width=True)

            _download_csv(ho_res["df"], "higher_order_ode_solution.csv", key="dl_ho_csv")
            st.success(f"**Plain-English Summary:** {ho_res['root_classification']}. {ho_res['resonance_reason']}")
            with st.expander("View Step-by-Step Derivation"):
                for step in ho_res["steps"]:
                    st.markdown(step)
        except Exception as exc:
            st.error(f"Higher-Order ODE Error: {exc}")

    st.divider()

    st.subheader("3. EV Battery Cooling & Structural Resonance")
    st.session_state.setdefault("acad_bat_Tinit", 58.0)
    st.session_state.setdefault("acad_bat_Tamb", 25.0)
    st.session_state.setdefault("acad_bat_k", 0.0018)
    st.session_state.setdefault("acad_bat_P", 450.0)
    st.session_state.setdefault("acad_res_m", 250.0)
    st.session_state.setdefault("acad_res_c", 1200.0)
    st.session_state.setdefault("acad_res_k", 25000.0)

    c_bat, c_res = st.columns(2)
    with c_bat:
        st.markdown("**Battery Thermal Cooling**")
        t_in = st.slider("Initial Temp (°C)", 20.0, 80.0, key="acad_bat_Tinit", help="Initial cell temperature.")
        t_am = st.slider("Ambient Temp (°C)", 0.0, 45.0, key="acad_bat_Tamb", help="Coolant temperature.")
        k_c = st.slider("Cooling k (1/s)", 0.0002, 0.01, format="%.4f", key="acad_bat_k", help="Newton cooling rate.")
        p_w = st.slider("Heat Load (W)", 0.0, 2000.0, key="acad_bat_P", help="Internal heat generation.")
        bat_r = simulate_battery_cooling(t_in, t_am, k_c, p_w, 45000.0, 45.0)
        fig_b = go.Figure()
        fig_b.add_hline(y=45.0, line_dash="dash", line_color="#EF4444", annotation_text="45°C Safe Limit")
        fig_b.add_trace(go.Scatter(x=bat_r["time_min"], y=bat_r["temperature_c"], mode="lines", line=dict(color="#3B82F6", width=2.5), name="Temp (°C)"))
        _apply_plot_theme(fig_b, "Battery Thermal Curve", "Time (min)", "Temp (°C)", is_dark)
        st.plotly_chart(fig_b, use_container_width=True)
        _download_csv(bat_r["df"], "acad_battery_cooling.csv", key="dl_acad_bat_csv")
        st.info(f"**Plain-English Summary:** {bat_r['message']}")

    with c_res:
        st.markdown("**Spring-Mass-Damper Resonance**")
        m_a = st.slider("Mass m (kg)", 10.0, 1000.0, key="acad_res_m", help="Oscillating mass.")
        c_a = st.slider("Damping c (N·s/m)", 0.0, 5000.0, key="acad_res_c", help="Damping resistance.")
        k_a = st.slider("Stiffness k (N/m)", 500.0, 80000.0, key="acad_res_k", help="Spring stiffness.")
        wn = math.sqrt(k_a / m_a)
        res_r = simulate_resonance(m_a, c_a, k_a, 1000.0, (0.1, max(30.0, 2.5 * wn)))
        fig_r = go.Figure()
        fig_r.add_trace(go.Scatter(x=res_r["freq_response_df"]["Frequency (rad/s)"], y=res_r["freq_response_df"]["Amplitude"], mode="lines", line=dict(color="#10B981", width=2.5), name="X(ω)"))
        fig_r.add_vline(x=res_r["natural_freq_rad"], line_dash="dash", line_color="#EF4444", annotation_text="ωₙ")
        _apply_plot_theme(fig_r, "Resonance Amplitude Curve", "ω (rad/s)", "Amplitude (m)", is_dark)
        st.plotly_chart(fig_r, use_container_width=True)
        _download_csv(res_r["freq_response_df"], "acad_resonance.csv", key="dl_acad_res_csv")
        st.info(f"**Plain-English Summary:** {res_r['message']}")


def _render_academic_tab4_scientific() -> None:
    _how_to_use_box(
        "Scientific & Stats Suite",
        "Enter Real & Imaginary parts for Complex numbers, X/Y/Z components for Vectors, or pick a Base-N example.",
        "In the Statistics table at the bottom, double-click any cell or click '+' to add new data points.",
        "View interactive Argand plane vectors, 3D cross products, and outlier box plots.",
    )

    col_cpx, col_vec = st.columns(2)

    with col_cpx:
        st.subheader("1. Complex Numbers (Argand Plane)")
        st.session_state.setdefault("cpx_re1", 3.0)
        st.session_state.setdefault("cpx_im1", 4.0)
        st.session_state.setdefault("cpx_re2", 1.0)
        st.session_state.setdefault("cpx_im2", -2.0)
        st.session_state.setdefault("cpx_run", True)

        act_cpx = _tool_action_bar("acad_cpx")
        if act_cpx == "example":
            st.session_state["cpx_re1"] = 3.0
            st.session_state["cpx_im1"] = 4.0
            st.session_state["cpx_re2"] = 1.0
            st.session_state["cpx_im2"] = -2.0
            st.session_state["cpx_run"] = True
        elif act_cpx == "run":
            st.session_state["cpx_run"] = True
        elif act_cpx == "clear":
            st.session_state["cpx_re1"] = 0.0
            st.session_state["cpx_im1"] = 0.0
            st.session_state["cpx_re2"] = 0.0
            st.session_state["cpx_im2"] = 0.0
            st.session_state["cpx_run"] = False

        c_op = st.selectbox("Operation", ["multiply", "add", "subtract", "divide", "polar", "conjugate", "power", "roots"], key="cpx_op", help="Choose arithmetic, polar conversion, or De Moivre powers/roots.")
        cc1, cc2 = st.columns(2)
        re1 = cc1.number_input("z₁ Real (a₁)", key="cpx_re1", format="%.2f", help="Real part of first complex number.")
        im1 = cc2.number_input("z₁ Imag (b₁)", key="cpx_im1", format="%.2f", help="Imaginary coefficient of z₁.")
        cc3, cc4 = st.columns(2)
        re2 = cc3.number_input("z₂ Real / Exponent n", key="cpx_re2", format="%.2f", help="Real part of z₂, or integer/real n for De Moivre power/roots.")
        im2 = cc4.number_input("z₂ Imag (b₂)", key="cpx_im2", format="%.2f", help="Imaginary part of z₂ (ignored for power/roots).")

        if st.session_state.get("cpx_run", False):
            try:
                z1_s = f"({re1}) + ({im1})*i"
                z2_s = f"{re2}" if c_op in {"power", "roots"} else f"({re2}) + ({im2})*i"
                cpx_res = solve_complex(z1_s, z2_s, c_op)
                r_obj = cpx_res["result"]
                cm1, cm2 = st.columns(2)
                cm1.metric("Result", r_obj["display"])
                cm2.metric("Polar (r, θ°)", f"{r_obj['modulus']:.4g} ∠ {r_obj['argument_deg']:.2f}°")

                fig_arg = go.Figure()
                pts = [("z₁", cpx_res["z1"], "#3B82F6")]
                if cpx_res["z2"] and c_op in {"add", "subtract", "multiply", "divide"}:
                    pts.append(("z₂", cpx_res["z2"], "#10B981"))
                pts.append(("Result", r_obj, "#EF4444"))
                for label, pt, color in pts:
                    fig_arg.add_trace(go.Scatter(x=[0, pt["real"]], y=[0, pt["imag"]], mode="lines+markers", line=dict(color=color, width=2.5), marker=dict(size=8), name=label))
                if cpx_res["roots"]:
                    fig_arg.add_trace(go.Scatter(x=[rt["real"] for rt in cpx_res["roots"]], y=[rt["imag"] for rt in cpx_res["roots"]], mode="markers", marker=dict(size=10, color="#F59E0B", symbol="diamond"), name="Roots"))
                _apply_plot_theme(fig_arg, "Argand Complex Plane", "Re(z)", "Im(z)", is_dark)
                fig_arg.update_yaxes(scaleanchor="x", scaleratio=1)
                st.plotly_chart(fig_arg, use_container_width=True)

                cpx_table = pd.DataFrame(cpx_res["roots"] if cpx_res["roots"] else [r_obj])
                _download_csv(cpx_table, "complex_results.csv", key="dl_cpx_csv")
                st.success(f"**Plain-English Summary:** Result lies at radius {r_obj['modulus']:.4g} and angle {r_obj['argument_deg']:.2f}° on the complex plane.")
                with st.expander("View Step-by-Step Derivation"):
                    for step in cpx_res["steps"]:
                        st.markdown(step)
            except Exception as exc:
                st.error(f"Complex Error: {exc}")

    with col_vec:
        st.subheader("2. 2D / 3D Vector Operations")
        st.session_state.setdefault("v1x", 2.0)
        st.session_state.setdefault("v1y", 3.0)
        st.session_state.setdefault("v1z", 1.0)
        st.session_state.setdefault("v2x", 1.0)
        st.session_state.setdefault("v2y", -2.0)
        st.session_state.setdefault("v2z", 4.0)
        st.session_state.setdefault("acad_vec_run", True)

        act_vec = _tool_action_bar("acad_vec")
        if act_vec == "example":
            st.session_state["v1x"], st.session_state["v1y"], st.session_state["v1z"] = 2.0, 3.0, 1.0
            st.session_state["v2x"], st.session_state["v2y"], st.session_state["v2z"] = 1.0, -2.0, 4.0
            st.session_state["acad_vec_run"] = True
        elif act_vec == "run":
            st.session_state["acad_vec_run"] = True
        elif act_vec == "clear":
            for k in ("v1x", "v1y", "v1z", "v2x", "v2y", "v2z"):
                st.session_state[k] = 0.0
            st.session_state["acad_vec_run"] = False

        v_dim = st.radio("Dimension", [3, 2], horizontal=True, key="vec_dim", help="Switch between 2D planar and 3D spatial vectors.")
        vc1, vc2, vc3 = st.columns(3)
        v1_vals = [vc1.number_input("v₁ x", key="v1x", format="%.2f", help="v₁ x-component."), vc2.number_input("v₁ y", key="v1y", format="%.2f", help="v₁ y-component.")]
        if v_dim == 3:
            v1_vals.append(vc3.number_input("v₁ z", key="v1z", format="%.2f", help="v₁ z-component."))

        vc4, vc5, vc6 = st.columns(3)
        v2_vals = [vc4.number_input("v₂ x", key="v2x", format="%.2f", help="v₂ x-component."), vc5.number_input("v₂ y", key="v2y", format="%.2f", help="v₂ y-component.")]
        if v_dim == 3:
            v2_vals.append(vc6.number_input("v₂ z", key="v2z", format="%.2f", help="v₂ z-component."))

        if st.session_state.get("acad_vec_run", False):
            try:
                vec_res = solve_vectors(v1_vals, v2_vals)
                vm1, vm2, vm3 = st.columns(3)
                vm1.metric("Dot (v₁·v₂)", f"{vec_res['dot_product']:.4g}")
                vm2.metric("Angle (°)", f"{vec_res['angle_deg']:.2f}°" if vec_res["angle_deg"] is not None else "N/A")
                vm3.metric("|v₁|, |v₂|", f"{vec_res['magnitude_v1']:.3g}, {vec_res['magnitude_v2']:.3g}")

                v1_3 = vec_res["v1"] if vec_res["dimension"] == 3 else vec_res["v1"] + [0.0]
                v2_3 = vec_res["v2"] if vec_res["dimension"] == 3 else vec_res["v2"] + [0.0]
                fig_vec = go.Figure()
                for label, coords, color in [("v₁", v1_3, "#3B82F6"), ("v₂", v2_3, "#10B981"), ("v₁ × v₂", vec_res["cross_product"] or [0, 0, 0], "#EF4444")]:
                    fig_vec.add_trace(go.Scatter3d(x=[0, coords[0]], y=[0, coords[1]], z=[0, coords[2]], mode="lines+markers", line=dict(color=color, width=5), marker=dict(size=4), name=label))
                _apply_plot_theme(fig_vec, "3D Vector & Cross-Product Space", "X", "Y", is_dark, is_3d=True)
                fig_vec.update_layout(scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z"))
                st.plotly_chart(fig_vec, use_container_width=True)

                vec_df = pd.DataFrame(
                    [
                        {"Property": "Dot Product", "Value": str(vec_res["dot_product"])},
                        {"Property": "Cross Product", "Value": str(vec_res["cross_product"])},
                        {"Property": "Scalar Proj (v1 on v2)", "Value": str(vec_res["scalar_projection_v1_on_v2"])},
                        {"Property": "Vector Proj (v1 on v2)", "Value": str(vec_res["vector_projection_v1_on_v2"])},
                    ]
                )
                _download_csv(vec_df, "vector_operations.csv", key="dl_vec_csv")
                geom = "perpendicular (orthogonal)" if vec_res["is_orthogonal"] else ("parallel" if vec_res["is_parallel"] else f"at an angle of {vec_res['angle_deg']:.2f}°")
                st.success(f"**Plain-English Summary:** Vectors are {geom} with dot product {vec_res['dot_product']:.4g}.")
                with st.expander("View Step-by-Step Derivation"):
                    st.dataframe(vec_df, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"Vector Error: {exc}")

    st.divider()

    st.subheader("3. Base-N Number System Converter")
    base_presets = {"Binary: 101101": ("101101", 2), "Octal: 755": ("755", 8), "Decimal: 255": ("255", 10), "Hex: 2F": ("2F", 16), "Custom": ("42", 10)}
    st.session_state.setdefault("base_val", "101101")
    st.session_state.setdefault("base_from", 2)
    st.session_state.setdefault("acad_base_run", True)

    act_base = _tool_action_bar("acad_base")
    if act_base == "example":
        st.session_state["base_preset"] = "Binary: 101101"
        st.session_state["base_val"] = "101101"
        st.session_state["base_from"] = 2
        st.session_state["acad_base_run"] = True
    elif act_base == "run":
        st.session_state["acad_base_run"] = True
    elif act_base == "clear":
        st.session_state["base_val"] = "0"
        st.session_state["acad_base_run"] = False

    bc0, bc1, bc2 = st.columns([1.4, 1.4, 1.0])
    b_preset = bc0.selectbox("Quick Example", list(base_presets.keys()), key="base_preset", help="Pick a sample Binary, Octal, Decimal, or Hex number.")
    if st.session_state.get("base_last") != b_preset:
        bv, bb = base_presets[b_preset]
        st.session_state["base_val"] = bv
        st.session_state["base_from"] = bb
        st.session_state["base_last"] = b_preset
        st.session_state["acad_base_run"] = True

    val_str = bc1.text_input("Number Value", key="base_val", help="Valid digits: 0-1 (Bin), 0-7 (Oct), 0-9 (Dec), 0-9/A-F (Hex).")
    from_base = bc2.selectbox("Source Base", [2, 8, 10, 16], key="base_from", help="Base of the input number.")

    if st.session_state.get("acad_base_run", False):
        try:
            base_res = convert_base(val_str, int(from_base))
            bm1, bm2, bm3, bm4 = st.columns(4)
            bm1.metric("BIN (2)", base_res["binary"])
            bm2.metric("OCT (8)", base_res["octal"])
            bm3.metric("DEC (10)", base_res["decimal"])
            bm4.metric("HEX (16)", base_res["hexadecimal"])
            _download_csv(base_res["positional_df"], "base_n_breakdown.csv", key="dl_base_csv")
            st.success(f"**Plain-English Summary:** `{base_res['input']}` in base {from_base} equals {base_res['decimal']} in decimal and `0x{base_res['hexadecimal']}` in hexadecimal.")
            with st.expander("View Step-by-Step Derivation"):
                for step in base_res["steps"]:
                    st.markdown(step)
                st.dataframe(base_res["positional_df"], use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Base-N Error: {exc}")

    st.divider()

    st.subheader("4. Statistical & Outlier Profiler")
    sample_stats = [12.1, 12.4, 11.9, 12.2, 12.5, 12.0, 12.3, 11.8, 12.6, 12.2, 18.9, 6.4]
    st.session_state.setdefault("acad_stats_df", pd.DataFrame({"Value": sample_stats}))
    st.session_state.setdefault("acad_stats_run", True)

    act_st = _tool_action_bar("acad_stats")
    if act_st == "example":
        st.session_state["acad_stats_df"] = pd.DataFrame({"Value": sample_stats})
        st.session_state.pop("acad_stats_ed", None)
        st.session_state["acad_stats_run"] = True
    elif act_st == "run":
        st.session_state["acad_stats_run"] = True
    elif act_st == "clear":
        st.session_state["acad_stats_df"] = pd.DataFrame({"Value": [0.0, 0.0, 0.0]})
        st.session_state.pop("acad_stats_ed", None)
        st.session_state["acad_stats_run"] = False

    col_st_in, col_st_out = st.columns([0.9, 2.1])
    with col_st_in:
        stats_csv = st.file_uploader("Upload CSV (optional)", type=["csv"], key="stats_upload", help="Upload any numeric CSV column.")
        st.caption("**Data Values** — double-click cells or click `+` to add rows:")
        edited_stats = st.data_editor(st.session_state["acad_stats_df"], num_rows="dynamic", use_container_width=True, hide_index=True, key="acad_stats_ed")

    if stats_csv is not None:
        up_df = pd.read_csv(stats_csv).select_dtypes(include=[np.number])
        if not up_df.empty:
            col_choice = st.selectbox("Numeric Column", list(up_df.columns), key="stats_col")
            data_vals = up_df[col_choice].dropna().to_numpy(dtype=float)
            st.session_state["acad_stats_run"] = True
        else:
            st.error("Uploaded CSV contains no numeric columns.")
            return
    else:
        data_vals = pd.to_numeric(edited_stats["Value"], errors="coerce").dropna().to_numpy(dtype=float)

    if st.session_state.get("acad_stats_run", False) and data_vals.size > 0:
        try:
            st_res = analyze_statistics(data_vals)
            with col_st_out:
                sm1, sm2, sm3, sm4, sm5 = st.columns(5)
                sm1.metric("Mean", f"{st_res['mean']:.4g}")
                sm2.metric("Median", f"{st_res['median']:.4g}")
                sm3.metric("Std Dev", f"{st_res['std_sample']:.4g}")
                sm4.metric("IQR", f"{st_res['iqr']:.4g}")
                sm5.metric("Outliers", str(len(st_res["outliers"])))

                fig_st = make_subplots(rows=2, cols=1, row_heights=[0.35, 0.65], shared_xaxes=True, vertical_spacing=0.08)
                fig_st.add_trace(go.Box(x=data_vals, name="IQR Box", marker_color="#EF4444", line_color="#3B82F6", boxpoints="outliers"), row=1, col=1)
                fig_st.add_trace(go.Histogram(x=data_vals, name="Histogram", marker_color="#3B82F6", opacity=0.82), row=2, col=1)
                _apply_plot_theme(fig_st, "Distribution Histogram & IQR Box Plot", "Value", "Count", is_dark)
                fig_st.update_layout(showlegend=False)
                st.plotly_chart(fig_st, use_container_width=True)

            st.dataframe(st_res["summary_df"], use_container_width=True, hide_index=True)
            _download_csv(st_res["summary_df"], "statistical_summary.csv", key="dl_stats_csv")
            st.success(f"**Plain-English Summary:** Average is {st_res['mean']:.4g} (middle 50% spread IQR = {st_res['iqr']:.4g}) with {len(st_res['outliers'])} IQR outlier(s).")
            with st.expander("View Step-by-Step Derivation"):
                st.markdown(f"- **Tukey IQR Fences:** `[{st_res['lower_fence']:.4g}, {st_res['upper_fence']:.4g}]`")
                st.markdown(f"- **Detected Outliers:** `{st_res['outliers']}`")
        except Exception as exc:
            st.error(f"Statistics Error: {exc}")
    else:
        with col_st_out:
            st.info("Inputs reset. Edit values or click **Load Beginner Example**.")


# ---------------------------------------------------------------------------
# Mode-Driven 4-Tab Router
# ---------------------------------------------------------------------------
if is_industry:
    t1, t2, t3, t4 = st.tabs(
        [
            "Data Science PCA & Power Grids",
            "Quant Finance (IRR & Volatility)",
            "EV Thermal & Structural Dynamics",
            "Sensor Signal & Quality Profiler",
        ]
    )
    with t1:
        _render_industry_tab1_pca_grid()
    with t2:
        _render_industry_tab2_quant_finance()
    with t3:
        _render_industry_tab3_thermal_resonance()
    with t4:
        _render_industry_tab4_quality_profiler()
else:
    t1, t2, t3, t4 = st.tabs(
        [
            "Linear Systems & Eigen",
            "Root Finding & Finance",
            "Differential Equations",
            "Scientific & Stats Suite",
        ]
    )
    with t1:
        _render_academic_tab1_linear_algebra()
    with t2:
        _render_academic_tab2_root_finance()
    with t3:
        _render_academic_tab3_odes()
    with t4:
        _render_academic_tab4_scientific()