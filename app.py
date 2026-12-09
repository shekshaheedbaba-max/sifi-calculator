"""SIFI Calculator | Applied Math & Engineering Suite.

Interactive Streamlit dashboard bridging Academic Mathematics and Real-World
Engineering/Finance workflows across Linear Algebra, Root Finding & Finance,
Ordinary Differential Equations, and Scientific/Statistical Computing.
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

from solvers.root_finding import _parse_single_var_expr
from solvers import (
    analyze_statistics,
    convert_base,
    run_pca,
    simulate_battery_cooling,
    simulate_resonance,
    solve_complex,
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

# ---------------------------------------------------------------------------
# Page configuration & classic light academic styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SIFI Calculator | Applied Math & Engineering Suite",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .sifi-header {
            border-bottom: 1px solid #E5E7EB;
            padding-bottom: 0.75rem;
            margin-bottom: 1.25rem;
        }
        .sifi-badge {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            color: #1E40AF;
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            margin-bottom: 0.35rem;
        }
        div[data-testid="stMetric"] {
            background-color: #F9FAFB;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 0.7rem 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Shared UI utilities
# ---------------------------------------------------------------------------
def _apply_academic_plot_layout(fig: go.Figure, title: str, xaxis: str, yaxis: str) -> go.Figure:
    """Apply consistent crisp light styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#111827")),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#111827"),
        xaxis=dict(title=xaxis, showgrid=True, gridcolor="#E5E7EB", zeroline=True, zerolinecolor="#9CA3AF"),
        yaxis=dict(title=yaxis, showgrid=True, gridcolor="#E5E7EB", zeroline=True, zerolinecolor="#9CA3AF"),
        margin=dict(l=40, r=20, t=65, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def _download_csv(df: pd.DataFrame, filename: str, key: str) -> None:
    """Render standardized CSV download button for solver output tables."""
    if df is None or df.empty:
        return
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Results (.csv)",
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=key,
    )


def _parse_float_list(raw: str) -> list[float]:
    """Parse comma or space separated real numbers into a list of floats."""
    tokens = [t.strip() for t in raw.replace("\n", ",").split(",") if t.strip()]
    if not tokens:
        raise ValueError("Please enter at least one numeric value.")
    return [float(t) for t in tokens]


def _parse_matrix_text(raw: str) -> list[list[float]]:
    """Parse newline-separated rows of comma/space-separated numbers."""
    rows: list[list[float]] = []
    for line in raw.strip().splitlines():
        clean_line = line.strip()
        if not clean_line:
            continue
        vals = [float(x) for x in clean_line.replace(",", " ").split()]
        rows.append(vals)
    if not rows:
        raise ValueError("Matrix input cannot be empty.")
    n_cols = len(rows[0])
    if any(len(r) != n_cols for r in rows):
        raise ValueError("All rows in the matrix must have the same number of columns.")
    return rows


def _fmt_num_complex(z: complex | float) -> str:
    """Format a complex scalar cleanly for plot labels."""
    c = complex(z)
    if abs(c.imag) < 1e-9:
        return f"{c.real:.3g}"
    sign = "+" if c.imag >= 0 else "-"
    return f"{c.real:.3g}{sign}{abs(c.imag):.3g}i"


def _on_eigen_preset_change() -> None:
    """Update eigen matrix text when the user picks a preset."""
    choice = st.session_state.get("eigen_preset", "Custom Matrix")
    mapping = {
        "2x2 Diagonalizable (Academic)": "4, 1\n2, 3",
        "3x3 Principal Stress Tensor (Mechanical)": "120, 30, 0\n30, 80, 15\n0, 15, 60",
        "4x4 Numerical Adjacency / Vibration Matrix": "6, -2, 0, 0\n-2, 5, -2, 0\n0, -2, 5, -2\n0, 0, -2, 4",
    }
    if choice in mapping:
        st.session_state["eigen_matrix_text"] = mapping[choice]


def _on_iter_preset_change() -> None:
    """Update iterative solver A and b when the user picks a preset."""
    choice = st.session_state.get("iter_preset", "Custom")
    if choice == "3x3 Diagonally Dominant (Academic)":
        st.session_state["iter_A"] = "10, -1, 2\n-1, 11, -1\n2, -1, 10"
        st.session_state["iter_b"] = "6, 25, -11"
    elif choice == "DC Power Grid Load Flow (4-Bus)":
        st.session_state["iter_A"] = "10, -2, -3, 0\n-2, 9, -2, -3\n-3, -2, 11, -2\n0, -3, -2, 8"
        st.session_state["iter_b"] = "1.2, -0.5, 0.8, -0.4"


# ---------------------------------------------------------------------------
# Sidebar Mode Switcher & Global Quick Presets
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### SIFI Calculator")
    mode = st.radio(
        "Workspace Mode",
        ["Academic Math Mode", "Real-World Industry Mode"],
        index=0,
        key="workspace_mode",
        help="Tailors presets, terminology, and applied engineering/finance examples.",
    )
    is_industry = mode == "Real-World Industry Mode"

    st.divider()
    st.markdown("**Quick Presets**")
    if is_industry:
        st.caption(
            "Industry Mode active: DC Power Grid Load Flow, EV Battery Thermal Cooling, "
            "Project IRR (₹), Black-Scholes Implied Vol, and Structural Resonance."
        )
    else:
        st.caption(
            "Academic Mode active: Exact Eigen-decomposition, Jacobi/Gauss-Seidel, "
            "Newton/Bisection Roots, SymPy ODEs, Complex & Vector Algebra."
        )

    st.info("Click **Sample** inside any tool to populate inputs and run immediately.")


# Header
st.markdown(
    f"""
    <div class="sifi-header">
        <span class="sifi-badge">{mode}</span>
        <h1 style="margin:0; font-size:1.85rem; color:#111827;">SIFI Calculator — Applied Math & Engineering Suite</h1>
        <p style="margin:0.25rem 0 0 0; color:#4B5563;">
            Symbolic algebra, numerical solvers, financial modeling, and engineering simulations powered by SymPy, NumPy, SciPy & Plotly.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# TAB 1: Linear Systems & Eigen
# ---------------------------------------------------------------------------
def _render_tab_linear_algebra() -> None:
    # 1. Eigenvalues & Eigenvectors
    st.subheader("1. Eigenvalues & Eigenvectors")
    c_ctrl, c_btn = st.columns([4, 1])
    with c_btn:
        if st.button("Sample", key="eigen_load_sample", use_container_width=True):
            if is_industry:
                # 3D Principal Stress Tensor (MPa)
                st.session_state["eigen_matrix_text"] = "120, 30, 0\n30, 80, 15\n0, 15, 60"
            else:
                st.session_state["eigen_matrix_text"] = "4, 1\n2, 3"

    if "eigen_matrix_text" not in st.session_state:
        st.session_state["eigen_matrix_text"] = (
            "120, 30, 0\n30, 80, 15\n0, 15, 60" if is_industry else "4, 1\n2, 3"
        )

    with c_ctrl:
        st.selectbox(
            "Eigen Preset",
            [
                "Custom Matrix",
                "2x2 Diagonalizable (Academic)",
                "3x3 Principal Stress Tensor (Mechanical)",
                "4x4 Numerical Adjacency / Vibration Matrix",
            ],
            key="eigen_preset",
            on_change=_on_eigen_preset_change,
        )

    mat_text = st.text_area(
        "Square Matrix A (rows on new lines, comma or space separated)",
        key="eigen_matrix_text",
        height=110,
    )

    try:
        mat = _parse_matrix_text(mat_text)
        res = solve_eigen(mat)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Method", res["mode"].title())
        m2.metric("Det(A)", f"{res['determinant']:.6g}")
        m3.metric("Trace", f"{res['trace']:.6g}")
        m4.metric("Rank", str(res["rank"]))

        st.latex(rf"P(\lambda) = {res['characteristic_polynomial_latex']}")

        eigen_rows = []
        for idx, pair in enumerate(res["eigenpairs"], start=1):
            eigen_rows.append(
                {
                    "Mode": idx,
                    "Eigenvalue": pair["eigenvalue_display"],
                    "Multiplicity": pair["multiplicity"],
                    "Eigenvectors (LaTeX)": ", ".join(pair["eigenvectors_latex"]),
                }
            )
        eigen_df = pd.DataFrame(eigen_rows)

        col_tbl, col_plt = st.columns([1.1, 1.2])
        with col_tbl:
            st.dataframe(eigen_df, use_container_width=True, hide_index=True)
            _download_csv(eigen_df, "eigen_results.csv", key="dl_eigen_csv")

        with col_plt:
            dim = res["shape"][0]
            fig_eig = go.Figure()
            palette = ["#1E40AF", "#059669", "#D97706", "#DC2626"]
            if dim == 2:
                theta = np.linspace(0, 2 * np.pi, 100)
                fig_eig.add_trace(
                    go.Scatter(
                        x=np.cos(theta),
                        y=np.sin(theta),
                        mode="lines",
                        line=dict(color="#D1D5DB", dash="dot"),
                        name="Unit Circle",
                    )
                )
                for idx, vec in enumerate(res["eigenvectors_numeric"]):
                    vx, vy = float(np.real(vec[0])), float(np.real(vec[1]))
                    norm = math.hypot(vx, vy) or 1.0
                    vx, vy = vx / norm, vy / norm
                    fig_eig.add_trace(
                        go.Scatter(
                            x=[0, vx],
                            y=[0, vy],
                            mode="lines+markers",
                            line=dict(width=3, color=palette[idx % len(palette)]),
                            marker=dict(size=8),
                            name=f"v{idx + 1} (λ={_fmt_num_complex(res['eigenvalues_numeric'][idx])})",
                        )
                    )
                _apply_academic_plot_layout(fig_eig, "Normalized Eigenvectors (2D)", "x", "y")
                fig_eig.update_yaxes(scaleanchor="x", scaleratio=1)
            else:
                for idx, vec in enumerate(res["eigenvectors_numeric"][:4]):
                    coords = [float(np.real(c)) for c in vec[:3]]
                    norm = math.sqrt(sum(c * c for c in coords)) or 1.0
                    coords = [c / norm for c in coords]
                    fig_eig.add_trace(
                        go.Scatter3d(
                            x=[0, coords[0]],
                            y=[0, coords[1]],
                            z=[0, coords[2]],
                            mode="lines+markers",
                            line=dict(width=5, color=palette[idx % len(palette)]),
                            marker=dict(size=4),
                            name=f"v{idx + 1}",
                        )
                    )
                fig_eig.update_layout(
                    title="Normalized Eigenvector Directions (3D Projection)",
                    template="plotly_white",
                    margin=dict(l=10, r=10, t=65, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                    scene=dict(xaxis_title="e1", yaxis_title="e2", zaxis_title="e3"),
                )
            st.plotly_chart(fig_eig, use_container_width=True)

        with st.expander("View Step-by-Step Derivation"):
            for step in res["steps"]:
                st.markdown(step)
    except Exception as exc:
        st.error(f"Eigenvalue Error: {exc}")

    st.divider()

    # 2. Jacobi & Gauss-Seidel Iterative Solver
    st.subheader("2. Jacobi & Gauss-Seidel Iterative Linear Solver (Ax = b)")
    c1, c2, c3, c4 = st.columns([1.4, 1.2, 1.0, 1.0])
    with c4:
        st.write("")
        if st.button("Sample", key="iter_load_sample", use_container_width=True):
            if is_industry:
                st.session_state["iter_preset"] = "DC Power Grid Load Flow (4-Bus)"
                st.session_state["iter_A"] = "10, -2, -3, 0\n-2, 9, -2, -3\n-3, -2, 11, -2\n0, -3, -2, 8"
                st.session_state["iter_b"] = "1.2, -0.5, 0.8, -0.4"
            else:
                st.session_state["iter_preset"] = "3x3 Diagonally Dominant (Academic)"
                st.session_state["iter_A"] = "10, -1, 2\n-1, 11, -1\n2, -1, 10"
                st.session_state["iter_b"] = "6, 25, -11"

    if "iter_A" not in st.session_state:
        if is_industry:
            st.session_state["iter_A"] = "10, -2, -3, 0\n-2, 9, -2, -3\n-3, -2, 11, -2\n0, -3, -2, 8"
            st.session_state["iter_b"] = "1.2, -0.5, 0.8, -0.4"
        else:
            st.session_state["iter_A"] = "10, -1, 2\n-1, 11, -1\n2, -1, 10"
            st.session_state["iter_b"] = "6, 25, -11"

    with c1:
        st.selectbox(
            "System Preset",
            ["Custom", "3x3 Diagonally Dominant (Academic)", "DC Power Grid Load Flow (4-Bus)"],
            key="iter_preset",
            on_change=_on_iter_preset_change,
        )

    with c2:
        iter_method = st.selectbox("Method", ["gauss_seidel", "jacobi"], key="iter_method")
    with c3:
        iter_tol = st.number_input("Tolerance", min_value=1e-12, max_value=1e-1, value=1e-6, format="%.1e", key="iter_tol")

    col_a, col_b = st.columns([2, 1])
    with col_a:
        a_text = st.text_area("Coefficient Matrix A (or Bus Susceptance Matrix B)", key="iter_A", height=110)
    with col_b:
        b_text = st.text_input("RHS Vector b (or Bus Power Injections P)", key="iter_b")
        max_iter = st.number_input("Max Iterations", min_value=1, max_value=500, value=100, key="iter_max")

    try:
        A_mat = _parse_matrix_text(a_text)
        b_vec = _parse_float_list(b_text)
        res_sys = solve_iterative_system(A_mat, b_vec, method=iter_method, tol=iter_tol, max_iter=int(max_iter))

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Status", "Converged" if res_sys["converged"] else "Not Converged")
        s2.metric("Iter", str(res_sys["iterations"]))
        s3.metric("ρ(T)", f"{res_sys['spectral_radius']:.5f}")
        s4.metric("Residual", f"{res_sys['residual_norm']:.2e}")

        if res_sys["spectral_convergent"]:
            st.success(res_sys["message"])
        else:
            st.warning(res_sys["message"])

        iter_df = res_sys["iterations_df"]
        if not iter_df.empty:
            c_left, c_right = st.columns([1.1, 1.2])
            with c_left:
                sol_str = ", ".join(f"x_{i + 1} = {val:.6f}" for i, val in enumerate(res_sys["solution"]))
                st.markdown(f"**Solution Vector:** `{sol_str}`")
                st.dataframe(iter_df, use_container_width=True, hide_index=True)
                _download_csv(iter_df, "iterative_solver_history.csv", key="dl_iter_csv")

            with c_right:
                fig_conv = go.Figure()
                var_cols = [col for col in iter_df.columns if col.startswith("x_")]
                for col in var_cols:
                    fig_conv.add_trace(
                        go.Scatter(
                            x=iter_df["Iteration"],
                            y=iter_df[col],
                            mode="lines+markers",
                            name=col,
                        )
                    )
                _apply_academic_plot_layout(fig_conv, "State / Node Convergence Trajectory", "Iteration k", "Value")
                st.plotly_chart(fig_conv, use_container_width=True)

        with st.expander("View Step-by-Step Derivation"):
            st.markdown(
                f"- **Iteration Matrix Spectral Radius:** $\\rho(T) = {res_sys['spectral_radius']:.6f}$ "
                f"({'< 1 (convergent)' if res_sys['spectral_convergent'] else '>= 1 (may diverge)'})"
            )
            st.markdown(
                f"- **Strict Diagonal Dominance:** {'Yes' if res_sys['is_diagonally_dominant'] else 'No'}"
            )
            dom_df = pd.DataFrame(res_sys["diagonal_dominance_report"])
            st.dataframe(dom_df, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Linear System Error: {exc}")

    st.divider()

    # 3. CSV-based PCA Dimensionality Reduction
    st.subheader("3. PCA Dimensionality Reduction")
    p_col1, p_col2 = st.columns([3, 1])
    with p_col2:
        if st.button("Sample", key="pca_load_sample", use_container_width=True):
            rng = np.random.default_rng(42)
            base = rng.normal(0, 1, 60)
            sample_pca = pd.DataFrame(
                {
                    "Voltage_V": 400 + 8 * base + rng.normal(0, 1.2, 60),
                    "Current_A": 120 + 15 * base + rng.normal(0, 3.0, 60),
                    "Cell_Temp_C": 34 + 3.5 * base + rng.normal(0, 0.9, 60),
                    "Internal_Res_mOhm": 18 - 1.2 * base + rng.normal(0, 0.5, 60),
                }
            )
            st.session_state["pca_df"] = sample_pca

    with p_col1:
        uploaded_pca = st.file_uploader("Upload CSV dataset for PCA (numeric columns)", type=["csv"], key="pca_upload")
        if uploaded_pca is not None:
            st.session_state["pca_df"] = pd.read_csv(uploaded_pca)

    if "pca_df" not in st.session_state:
        rng = np.random.default_rng(42)
        base = rng.normal(0, 1, 60)
        st.session_state["pca_df"] = pd.DataFrame(
            {
                "Feature_1": 10 + 3 * base + rng.normal(0, 0.6, 60),
                "Feature_2": 25 + 6 * base + rng.normal(0, 1.1, 60),
                "Feature_3": 5 - 2 * base + rng.normal(0, 0.8, 60),
                "Feature_4": rng.normal(12, 1.5, 60),
            }
        )

    try:
        pca_res = run_pca(st.session_state["pca_df"])
        var_df = pca_res["variance_df"]
        scores_df = pca_res["scores_df"]
        loadings_df = pca_res["loadings_df"]

        col_scree, col_scatter = st.columns(2)
        with col_scree:
            fig_scree = go.Figure()
            fig_scree.add_trace(
                go.Bar(
                    x=var_df["Component"],
                    y=var_df["Explained Variance Ratio"] * 100.0,
                    name="Individual (%)",
                    marker_color="#1E40AF",
                )
            )
            fig_scree.add_trace(
                go.Scatter(
                    x=var_df["Component"],
                    y=var_df["Cumulative Variance Ratio"] * 100.0,
                    mode="lines+markers",
                    name="Cumulative (%)",
                    line=dict(color="#DC2626", width=2.5),
                )
            )
            _apply_academic_plot_layout(fig_scree, "Explained Variance Scree Plot", "Principal Component", "Variance Explained (%)")
            st.plotly_chart(fig_scree, use_container_width=True)

        with col_scatter:
            if pca_res["n_features"] >= 2:
                fig_pc = px.scatter(
                    scores_df,
                    x="PC1",
                    y="PC2",
                    color_discrete_sequence=["#1E40AF"],
                )
                _apply_academic_plot_layout(
                    fig_pc,
                    "2D Principal Component Projection",
                    f"PC1 ({pca_res['explained_variance_ratio'][0] * 100:.1f}%)",
                    f"PC2 ({pca_res['explained_variance_ratio'][1] * 100:.1f}%)",
                )
            else:
                fig_pc = px.scatter(scores_df, y="PC1", color_discrete_sequence=["#1E40AF"])
                _apply_academic_plot_layout(fig_pc, "1D Principal Component Projection", "Sample", "PC1")
            st.plotly_chart(fig_pc, use_container_width=True)

        st.dataframe(var_df, use_container_width=True, hide_index=True)
        _download_csv(scores_df.reset_index(), "pca_projected_scores.csv", key="dl_pca_csv")

        with st.expander("View Step-by-Step Derivation"):
            st.markdown(
                f"Standardized **{pca_res['n_samples']} observations** across **{pca_res['n_features']} features** "
                "using $Z = (X - \\mu) / s$, then computed symmetric covariance eigendecomposition $\\Sigma = V \\Lambda V^T$."
            )
            st.markdown("**Feature Loadings Matrix:**")
            st.dataframe(loadings_df, use_container_width=True)
    except Exception as exc:
        st.error(f"PCA Error: {exc}")


# ---------------------------------------------------------------------------
# TAB 2: Root Finding & Finance
# ---------------------------------------------------------------------------
def _render_tab_root_finance() -> None:
    # 1. Bisection & Newton-Raphson
    st.subheader("1. Numerical Root Finding (Bisection & Newton-Raphson)")
    r_c1, r_c2, r_c3 = st.columns([2.2, 1.2, 1.0])
    with r_c3:
        st.write("")
        if st.button("Sample", key="root_load_sample", use_container_width=True):
            st.session_state["root_expr"] = "x^3 - 2*x - 5"
            st.session_state["root_x0"] = 2.0
            st.session_state["root_a"] = 2.0
            st.session_state["root_b"] = 3.0

    if "root_expr" not in st.session_state:
        st.session_state["root_expr"] = "x^3 - 2*x - 5"
        st.session_state["root_x0"] = 2.0
        st.session_state["root_a"] = 2.0
        st.session_state["root_b"] = 3.0

    with r_c1:
        expr_str = st.text_input("Function f(x) = 0", key="root_expr")
    with r_c2:
        root_method = st.selectbox("Method", ["newton", "bisection"], key="root_method")

    p1, p2, p3, p4, p5 = st.columns(5)
    with p1:
        x0 = st.number_input("Initial Guess x₀", key="root_x0", format="%.4f")
    with p2:
        a_val = st.number_input("Bracket a", key="root_a", format="%.4f")
    with p3:
        b_val = st.number_input("Bracket b", key="root_b", format="%.4f")
    with p4:
        root_tol = st.number_input("Tolerance", min_value=1e-12, max_value=1e-1, value=1e-6, format="%.1e", key="root_tol")
    with p5:
        root_max_iter = st.number_input("Max Iter", min_value=1, max_value=200, value=50, key="root_max_iter")

    try:
        root_res = solve_root(
            expr_str,
            method=root_method,
            x0=float(x0),
            a=float(a_val),
            b=float(b_val),
            tol=float(root_tol),
            max_iter=int(root_max_iter),
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Root x*", f"{root_res['root']:.8g}" if root_res["root"] is not None else "N/A")
        m2.metric("f(x*)", f"{root_res['f_at_root']:.2e}" if root_res["f_at_root"] is not None else "N/A")
        m3.metric("Iter", str(root_res["iterations"]))

        if root_res["converged"]:
            st.success(root_res["message"])
        else:
            st.warning(root_res["message"])

        col_tbl, col_plt = st.columns([1.05, 1.25])
        iter_df = root_res["iterations_df"]
        with col_tbl:
            st.dataframe(iter_df, use_container_width=True, hide_index=True)
            _download_csv(iter_df, "root_finding_iterations.csv", key="dl_root_csv")

        with col_plt:
            parsed_expr, x_sym = _parse_single_var_expr(expr_str)
            f_plot = sp.lambdify(x_sym, parsed_expr, modules=["numpy"])
            center = root_res["root"] if root_res["root"] is not None else float(x0)
            span_lo = min(float(a_val), center - 2.0)
            span_hi = max(float(b_val), center + 2.0)
            xs = np.linspace(span_lo, span_hi, 300)
            ys = np.broadcast_to(np.asarray(np.real(f_plot(xs)), dtype=float), xs.shape)

            fig_root = go.Figure()
            fig_root.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#1E40AF", width=2.5), name="f(x)"))
            fig_root.add_hline(y=0, line_color="#6B7280", line_width=1)

            if root_method == "bisection":
                fig_root.add_vline(x=float(a_val), line_dash="dash", line_color="#059669", annotation_text="a")
                fig_root.add_vline(x=float(b_val), line_dash="dash", line_color="#059669", annotation_text="b")
            elif not iter_df.empty:
                # Plot tangent line from initial guess x0
                df_expr = sp.diff(parsed_expr, x_sym)
                df_plot = sp.lambdify(x_sym, df_expr, modules=["numpy"])
                fx0 = float(np.real(f_plot(float(x0))))
                dfx0 = float(np.real(df_plot(float(x0))))
                tx = np.linspace(float(x0) - 1.5, float(x0) + 1.5, 50)
                ty = fx0 + dfx0 * (tx - float(x0))
                fig_root.add_trace(
                    go.Scatter(x=tx, y=ty, mode="lines", line=dict(color="#D97706", dash="dash"), name="Tangent at x₀")
                )

            if root_res["root"] is not None:
                fig_root.add_trace(
                    go.Scatter(
                        x=[root_res["root"]],
                        y=[root_res["f_at_root"]],
                        mode="markers",
                        marker=dict(size=10, color="#DC2626"),
                        name="Root x*",
                    )
                )
            _apply_academic_plot_layout(fig_root, "Function Curve & Root Localization", "x", "f(x)")
            st.plotly_chart(fig_root, use_container_width=True)

        with st.expander("View Step-by-Step Derivation"):
            st.latex(rf"f(x) = {root_res['expr_latex']}, \quad f'(x) = {root_res['derivative_latex']}")
            st.markdown(
                "Newton-Raphson update: $x_{n+1} = x_n - \\frac{f(x_n)}{f'(x_n)}$; "
                "Bisection halves $[a, b]$ while preserving $f(a)\\cdot f(b) < 0$."
            )
    except Exception as exc:
        st.error(f"Root Finding Error: {exc}")

    st.divider()

    # 2. Symbolic Inequality Solver
    st.subheader("2. Symbolic Inequality Solver")
    iq_c1, iq_c2 = st.columns([4, 1])
    with iq_c2:
        st.write("")
        if st.button("Sample", key="ineq_load_sample", use_container_width=True):
            st.session_state["ineq_input"] = "x^2 - 5x + 6 <= 0"

    if "ineq_input" not in st.session_state:
        st.session_state["ineq_input"] = "x^2 - 4 >= 0"

    with iq_c1:
        ineq_str = st.text_input("Univariate Inequality (e.g., x^2 - 4 >= 0 or 1 < 2x + 3 <= 7)", key="ineq_input")

    try:
        ineq_res = solve_inequality(ineq_str)
        st.markdown(f"**Interval Solution:** `{ineq_res['interval_notation']}`")
        st.latex(ineq_res["set_latex"])

        # Number-line interval plot
        fig_nl = go.Figure()
        intervals = ineq_res["intervals"]
        finite_pts = [
            v
            for iv in intervals
            for v in (iv["start"], iv["end"])
            if math.isfinite(v)
        ]
        lo = min(finite_pts) - 3.0 if finite_pts else -5.0
        hi = max(finite_pts) + 3.0 if finite_pts else 5.0

        fig_nl.add_trace(go.Scatter(x=[lo, hi], y=[0, 0], mode="lines", line=dict(color="#D1D5DB", width=3), showlegend=False))
        for idx, iv in enumerate(intervals):
            x_s = lo if not math.isfinite(iv["start"]) else iv["start"]
            x_e = hi if not math.isfinite(iv["end"]) else iv["end"]
            fig_nl.add_trace(
                go.Scatter(
                    x=[x_s, x_e],
                    y=[0, 0],
                    mode="lines",
                    line=dict(color="#1E40AF", width=7),
                    name=f"Interval {idx + 1}",
                )
            )
            for bound_val, is_open in ((iv["start"], iv["left_open"]), (iv["end"], iv["right_open"])):
                if math.isfinite(bound_val):
                    fig_nl.add_trace(
                        go.Scatter(
                            x=[bound_val],
                            y=[0],
                            mode="markers",
                            marker=dict(
                                size=11,
                                color="#FFFFFF" if is_open else "#1E40AF",
                                line=dict(color="#1E40AF", width=2.5),
                            ),
                            showlegend=False,
                        )
                    )
        _apply_academic_plot_layout(fig_nl, "Solution Interval Number Line", "x", "")
        fig_nl.update_yaxes(visible=False, range=[-0.6, 0.6])
        fig_nl.update_layout(height=225)
        st.plotly_chart(fig_nl, use_container_width=True)

        ineq_df = pd.DataFrame(intervals) if intervals else pd.DataFrame([{"type": "empty", "start": None, "end": None}])
        _download_csv(ineq_df, "inequality_intervals.csv", key="dl_ineq_csv")

        with st.expander("View Step-by-Step Derivation"):
            st.latex(rf"\text{{Parsed: }} {ineq_res['input_latex']} \implies {ineq_res['relational_latex']}")
    except Exception as exc:
        st.error(f"Inequality Error: {exc}")

    st.divider()

    # 3 & 4. Financial Solvers (Project IRR in ₹ & Black-Scholes Implied Vol)
    col_irr, col_iv = st.columns(2)

    with col_irr:
        st.subheader("3. Project IRR Calculator (₹)")
        if st.button("Sample", key="irr_load_sample"):
            st.session_state["irr_flows"] = "-500000, 140000, 165000, 190000, 220000"
        if "irr_flows" not in st.session_state:
            st.session_state["irr_flows"] = "-500000, 140000, 165000, 190000, 220000"

        cf_text = st.text_input("Cash Flows in ₹ (t=0, t=1, ...)", key="irr_flows")
        try:
            flows = _parse_float_list(cf_text)
            irr_res = solve_irr(flows)

            im1, im2 = st.columns(2)
            im1.metric("IRR (%)", f"{irr_res['irr_percent']:.3f}%" if irr_res["irr_percent"] is not None else "N/A")
            im2.metric("NPV (₹)", f"₹{irr_res['npv_at_irr']:,.2f}" if irr_res["npv_at_irr"] is not None else "N/A")

            curve_df = irr_res["npv_curve_df"]
            fig_irr = go.Figure()
            fig_irr.add_trace(
                go.Scatter(
                    x=curve_df["Discount Rate (%)"],
                    y=curve_df["NPV"],
                    mode="lines",
                    line=dict(color="#1E40AF", width=2.5),
                    name="NPV(r)",
                )
            )
            fig_irr.add_hline(y=0, line_color="#6B7280", line_dash="dash")
            if irr_res["irr_percent"] is not None:
                fig_irr.add_trace(
                    go.Scatter(
                        x=[irr_res["irr_percent"]],
                        y=[0.0],
                        mode="markers",
                        marker=dict(size=10, color="#DC2626"),
                        name="IRR",
                    )
                )
            _apply_academic_plot_layout(fig_irr, "NPV Profile Curve (₹)", "Discount Rate (%)", "NPV (₹)")
            st.plotly_chart(fig_irr, use_container_width=True)

            _download_csv(curve_df, "irr_npv_curve.csv", key="dl_irr_csv")
            with st.expander("View Step-by-Step Derivation"):
                st.markdown(irr_res["message"])
                st.latex(r"\text{NPV}(r) = \sum_{t=0}^{N-1} \frac{CF_t}{(1 + r)^t} = 0")
        except Exception as exc:
            st.error(f"IRR Error: {exc}")

    with col_iv:
        st.subheader("4. Black-Scholes Implied Volatility")
        if st.button("Sample", key="iv_load_sample"):
            st.session_state["iv_price"] = 10.45
            st.session_state["iv_S"] = 100.0
            st.session_state["iv_K"] = 100.0
            st.session_state["iv_T"] = 1.0
            st.session_state["iv_r"] = 0.05

        if "iv_price" not in st.session_state:
            st.session_state["iv_price"] = 10.45
            st.session_state["iv_S"] = 100.0
            st.session_state["iv_K"] = 100.0
            st.session_state["iv_T"] = 1.0
            st.session_state["iv_r"] = 0.05

        ic1, ic2, ic3 = st.columns(3)
        mkt_p = ic1.number_input("Option Price", min_value=0.01, key="iv_price", format="%.2f")
        spot_s = ic2.number_input("Spot S", min_value=0.01, key="iv_S", format="%.2f")
        strike_k = ic3.number_input("Strike K", min_value=0.01, key="iv_K", format="%.2f")

        ic4, ic5, ic6 = st.columns(3)
        time_t = ic4.number_input("Maturity T (yrs)", min_value=0.01, key="iv_T", format="%.2f")
        rate_r = ic5.number_input("Rate r", key="iv_r", format="%.4f")
        opt_type = ic6.selectbox("Option Type", ["call", "put"], key="iv_type")

        try:
            iv_res = solve_implied_vol(float(mkt_p), float(spot_s), float(strike_k), float(time_t), float(rate_r), opt_type)
            if iv_res["converged"]:
                vm1, vm2 = st.columns(2)
                vm1.metric("Implied Vol (σ)", f"{iv_res['implied_volatility_percent']:.2f}%")
                vm2.metric("Model Price", f"{iv_res['bs_price']:.4f}")
                greeks_df = pd.DataFrame(
                    [{"Greek": k.title(), "Value": v} for k, v in iv_res["greeks"].items()]
                )
                st.dataframe(greeks_df, use_container_width=True, hide_index=True)
                _download_csv(greeks_df, "black_scholes_greeks.csv", key="dl_iv_csv")
            else:
                st.warning(iv_res["message"])

            with st.expander("View Step-by-Step Derivation"):
                st.markdown(iv_res["message"])
                st.latex(
                    r"C = S\Phi(d_1) - Ke^{-rT}\Phi(d_2), \quad "
                    r"\sigma_{n+1} = \sigma_n - \frac{BS(\sigma_n) - P_{\text{mkt}}}{\mathcal{V}(\sigma_n)}"
                )
        except Exception as exc:
            st.error(f"Implied Volatility Error: {exc}")


# ---------------------------------------------------------------------------
# TAB 3: Differential Equations
# ---------------------------------------------------------------------------
def _render_tab_odes() -> None:
    # 1. 1st-Order ODEs
    st.subheader("1. First-Order Ordinary Differential Equations (SymPy + RK4)")
    o1, o2 = st.columns([4, 1])
    with o2:
        st.write("")
        if st.button("Sample", key="ode1_load_sample", use_container_width=True):
            st.session_state["ode1_expr"] = "dy/dt + 2*y = exp(-t)"
            st.session_state["ode1_y0"] = 1.0
            st.session_state["ode1_t1"] = 5.0

    if "ode1_expr" not in st.session_state:
        st.session_state["ode1_expr"] = "dy/dt + 2*y = exp(-t)"
        st.session_state["ode1_y0"] = 1.0
        st.session_state["ode1_t1"] = 5.0

    with o1:
        ode1_str = st.text_input("1st-Order ODE (e.g., dy/dt + 2*y = exp(-t) or (2*t*y+1)*dt + (t^2+2*y)*dy = 0)", key="ode1_expr")

    op1, op2, op3, op4 = st.columns(4)
    y0_1 = op1.number_input("Initial Value y(t₀)", key="ode1_y0", format="%.3f")
    t0_1 = op2.number_input("t₀", value=0.0, key="ode1_t0", format="%.2f")
    t1_1 = op3.number_input("t₁", key="ode1_t1", format="%.2f")
    dt_1 = op4.number_input("RK4 Step dt", min_value=0.005, max_value=1.0, value=0.05, format="%.3f", key="ode1_dt")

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
            fig_ode1.add_trace(
                go.Scatter(x=res_ode1["t"], y=res_ode1["y"], mode="lines", line=dict(color="#1E40AF", width=2.5), name="RK4 y(t)")
            )
            _apply_academic_plot_layout(fig_ode1, "RK4 Numerical Trajectory", "t", "y(t)")
            st.plotly_chart(fig_ode1, use_container_width=True)

        with st.expander("View Step-by-Step Derivation"):
            st.latex(res_ode1["ode_latex"])
            for step in res_ode1["steps"]:
                st.markdown(step)
    except Exception as exc:
        st.error(f"1st-Order ODE Error: {exc}")

    st.divider()

    # 2. EV Battery Thermal Cooling Simulator
    st.subheader("2. EV Li-Ion Battery Thermal Cooling Simulator")
    if st.button("Sample", key="bat_load_sample"):
        st.session_state["bat_Tinit"] = 58.0
        st.session_state["bat_Tamb"] = 25.0
        st.session_state["bat_k"] = 0.0018
        st.session_state["bat_P"] = 450.0
        st.session_state["bat_C"] = 45000.0
        st.session_state["bat_dur"] = 45.0

    st.session_state.setdefault("bat_Tinit", 58.0)
    st.session_state.setdefault("bat_Tamb", 25.0)
    st.session_state.setdefault("bat_k", 0.0018)
    st.session_state.setdefault("bat_P", 450.0)
    st.session_state.setdefault("bat_C", 45000.0)
    st.session_state.setdefault("bat_dur", 45.0)

    b1, b2, b3 = st.columns(3)
    T_init = b1.slider("Initial Pack Temp (°C)", 20.0, 80.0, key="bat_Tinit")
    T_amb = b2.slider("Ambient Coolant Temp (°C)", 0.0, 45.0, key="bat_Tamb")
    k_cool = b3.slider("Cooling Rate k (1/s)", 0.0002, 0.01, format="%.4f", key="bat_k")

    b4, b5, b6 = st.columns(3)
    heat_w = b4.slider("Internal Heat Gen P (W)", 0.0, 2000.0, key="bat_P")
    therm_c = b5.slider("Thermal Mass C (J/K)", 10000.0, 100000.0, key="bat_C")
    dur_min = b6.slider("Simulation Duration (min)", 5.0, 120.0, key="bat_dur")

    try:
        bat_res = simulate_battery_cooling(T_init, T_amb, k_cool, heat_w, therm_c, dur_min)
        bm1, bm2, bm3 = st.columns(3)
        bm1.metric("Peak Temp", f"{bat_res['peak_temp']:.2f} °C")
        bm2.metric("Steady Temp", f"{bat_res['steady_state_temp']:.2f} °C")
        safe_txt = f"{bat_res['time_to_safe_min']:.2f} min" if bat_res["time_to_safe_min"] is not None else "Not Reached"
        bm3.metric("Time < 45°C", safe_txt)

        fig_bat = go.Figure()
        fig_bat.add_hrect(y0=0, y1=45.0, fillcolor="#ECFDF5", opacity=0.55, line_width=0)
        fig_bat.add_hline(y=45.0, line_dash="dash", line_color="#059669", annotation_text="Safe Threshold (45°C)")
        fig_bat.add_trace(
            go.Scatter(
                x=bat_res["time_min"],
                y=bat_res["temperature_c"],
                mode="lines",
                line=dict(color="#DC2626", width=2.7),
                name="Pack Temp (°C)",
            )
        )
        _apply_academic_plot_layout(fig_bat, "Battery Pack Thermal Profile", "Time (min)", "Temperature (°C)")
        st.plotly_chart(fig_bat, use_container_width=True)

        _download_csv(bat_res["df"], "ev_battery_cooling.csv", key="dl_bat_csv")
        with st.expander("View Step-by-Step Derivation"):
            st.markdown(bat_res["message"])
            st.latex(bat_res["analytical_latex"])
    except Exception as exc:
        st.error(f"Battery Simulation Error: {exc}")

    st.divider()

    # 3. 2nd/3rd-Order Linear ODEs & Phase Portraits
    st.subheader("3. 2nd & 3rd-Order Linear ODEs & Phase Portraits")
    ho1, ho2 = st.columns([4, 1])
    with ho2:
        st.write("")
        if st.button("Sample", key="ho_load_sample", use_container_width=True):
            st.session_state["ho_order"] = 2
            st.session_state["ho_coeffs"] = "1, 0.4, 4"
            st.session_state["ho_forcing"] = "2*cos(1.8*t)"
            st.session_state["ho_ivp"] = "1.0, 0.0"

    if "ho_coeffs" not in st.session_state:
        st.session_state["ho_coeffs"] = "1, 0.4, 4"
        st.session_state["ho_forcing"] = "2*cos(1.8*t)"
        st.session_state["ho_ivp"] = "1.0, 0.0"

    with ho1:
        hc1, hc2, hc3, hc4 = st.columns([0.8, 1.3, 1.3, 1.1])
        ode_order = hc1.selectbox("Order", [2, 3], key="ho_order")
        coeffs_str = hc2.text_input("Coefficients [a, b, c(, d)]", key="ho_coeffs")
        forcing_str = hc3.text_input("Forcing f(t)", key="ho_forcing")
        ivp_str = hc4.text_input("IVP [y(0), y'(0)(, y''(0))]", key="ho_ivp")

    try:
        coeffs = _parse_float_list(coeffs_str)
        ivp = _parse_float_list(ivp_str)
        ho_res = solve_higher_order_ode(int(ode_order), coeffs, forcing_str, ivp, (0.0, 20.0))

        st.markdown(f"**Root Classification:** {ho_res['root_classification']}")
        if ho_res["resonance_detected"]:
            st.warning(ho_res["resonance_reason"])
        if ho_res["full_solution_latex"]:
            st.latex(ho_res["full_solution_latex"])

        col_time, col_phase = st.columns(2)
        with col_time:
            fig_ht = go.Figure()
            fig_ht.add_trace(go.Scatter(x=ho_res["t"], y=ho_res["y"], mode="lines", line=dict(color="#1E40AF", width=2.5), name="y(t)"))
            _apply_academic_plot_layout(fig_ht, "Time-Domain Response y(t)", "t", "y(t)")
            st.plotly_chart(fig_ht, use_container_width=True)

        with col_phase:
            fig_ph = go.Figure()
            fig_ph.add_trace(go.Scatter(x=ho_res["y"], y=ho_res["dy"], mode="lines", line=dict(color="#059669", width=2.2), name="Phase Trajectory"))
            fig_ph.add_trace(go.Scatter(x=[ho_res["y"][0]], y=[ho_res["dy"][0]], mode="markers", marker=dict(size=9, color="#DC2626"), name="Start"))
            _apply_academic_plot_layout(fig_ph, "Phase Portrait (y vs y')", "y(t)", "y'(t)")
            st.plotly_chart(fig_ph, use_container_width=True)

        _download_csv(ho_res["df"], "higher_order_ode_solution.csv", key="dl_ho_csv")
        with st.expander("View Step-by-Step Derivation"):
            for step in ho_res["steps"]:
                st.markdown(step)
    except Exception as exc:
        st.error(f"Higher-Order ODE Error: {exc}")

    st.divider()

    # 4. Structural/Suspension Resonance Analyzer
    st.subheader("4. Structural / Suspension Resonance Analyzer")
    if st.button("Sample", key="res_load_sample"):
        st.session_state["res_m"] = 250.0
        st.session_state["res_c"] = 1200.0
        st.session_state["res_k"] = 25000.0
        st.session_state["res_f0"] = 1000.0

    st.session_state.setdefault("res_m", 250.0)
    st.session_state.setdefault("res_c", 1200.0)
    st.session_state.setdefault("res_k", 25000.0)
    st.session_state.setdefault("res_f0", 1000.0)

    rs1, rs2, rs3, rs4 = st.columns(4)
    mass_m = rs1.slider("Mass m (kg)", 10.0, 1000.0, key="res_m")
    damp_c = rs2.slider("Damping c (N·s/m)", 0.0, 5000.0, key="res_c")
    stiff_k = rs3.slider("Stiffness k (N/m)", 500.0, 80000.0, key="res_k")
    force_f0 = rs4.slider("Forcing F₀ (N)", 50.0, 5000.0, key="res_f0")

    try:
        wn_est = math.sqrt(stiff_k / mass_m)
        res_sim = simulate_resonance(mass_m, damp_c, stiff_k, force_f0, (0.1, max(30.0, 2.5 * wn_est)))

        rm1, rm2, rm3, rm4 = st.columns(4)
        rm1.metric("ωₙ (rad/s)", f"{res_sim['natural_freq_rad']:.3f}")
        rm2.metric("Damping ζ", f"{res_sim['damping_ratio']:.4f}")
        rm3.metric("Regime", res_sim["damping_regime"])
        pk = res_sim["peak_amplitude"]
        rm4.metric("Peak Amp", f"{pk:.4f} m" if math.isfinite(pk) else "∞")

        fr_df = res_sim["freq_response_df"]
        tm_df = res_sim["time_response_df"]
        rc1, rc2 = st.columns(2)
        with rc1:
            fig_fr = go.Figure()
            fig_fr.add_trace(
                go.Scatter(x=fr_df["Frequency (rad/s)"], y=fr_df["Amplitude"], mode="lines", line=dict(color="#1E40AF", width=2.5), name="X(ω)")
            )
            fig_fr.add_vline(x=res_sim["natural_freq_rad"], line_dash="dash", line_color="#DC2626", annotation_text="ωₙ")
            _apply_academic_plot_layout(fig_fr, "Amplitude-Frequency Response", "Driving Frequency ω (rad/s)", "Amplitude X(ω) (m)")
            st.plotly_chart(fig_fr, use_container_width=True)

        with rc2:
            fig_tm = go.Figure()
            fig_tm.add_trace(
                go.Scatter(x=tm_df["Time (s)"], y=tm_df["Displacement (m)"], mode="lines", line=dict(color="#059669", width=2.2), name="x(t)")
            )
            _apply_academic_plot_layout(fig_tm, f"Time-Domain Displacement at ω = {res_sim['driving_freq_used']:.2f} rad/s", "Time (s)", "Displacement (m)")
            st.plotly_chart(fig_tm, use_container_width=True)

        _download_csv(fr_df, "resonance_frequency_response.csv", key="dl_res_csv")
        with st.expander("View Step-by-Step Derivation"):
            st.markdown(res_sim["message"])
            st.latex(
                r"\omega_n = \sqrt{\frac{k}{m}}, \quad \zeta = \frac{c}{2\sqrt{mk}}, \quad "
                r"X(\omega) = \frac{F_0}{\sqrt{(k - m\omega^2)^2 + (c\omega)^2}}"
            )
    except Exception as exc:
        st.error(f"Resonance Simulation Error: {exc}")


# ---------------------------------------------------------------------------
# TAB 4: Scientific & Stats Suite
# ---------------------------------------------------------------------------
def _render_tab_scientific() -> None:
    # 1. Complex Numbers & Argand Plane
    col_cpx, col_vec = st.columns(2)

    with col_cpx:
        st.subheader("1. Complex Numbers (Argand Plane)")
        if st.button("Sample", key="cpx_load_sample"):
            st.session_state["cpx_z1"] = "3 + 4i"
            st.session_state["cpx_z2"] = "1 - 2i"

        if "cpx_z1" not in st.session_state:
            st.session_state["cpx_z1"] = "3 + 4i"
            st.session_state["cpx_z2"] = "1 - 2i"

        cz1 = st.text_input("z₁", key="cpx_z1")
        cz2 = st.text_input("z₂ (or exponent/root order n)", key="cpx_z2")
        c_op = st.selectbox(
            "Operation",
            ["multiply", "add", "subtract", "divide", "polar", "conjugate", "power", "roots"],
            key="cpx_op",
        )

        try:
            cpx_res = solve_complex(cz1, cz2, c_op)
            r_obj = cpx_res["result"]
            cm1, cm2 = st.columns(2)
            cm1.metric("Result", r_obj["display"])
            cm2.metric("Polar (r, θ°)", f"{r_obj['modulus']:.4g} ∠ {r_obj['argument_deg']:.2f}°")

            fig_arg = go.Figure()
            pts = [("z₁", cpx_res["z1"], "#1E40AF")]
            if cpx_res["z2"] and c_op in {"add", "subtract", "multiply", "divide"}:
                pts.append(("z₂", cpx_res["z2"], "#059669"))
            pts.append(("Result", r_obj, "#DC2626"))

            for label, pt, color in pts:
                fig_arg.add_trace(
                    go.Scatter(
                        x=[0, pt["real"]],
                        y=[0, pt["imag"]],
                        mode="lines+markers",
                        line=dict(color=color, width=2.5),
                        marker=dict(size=8),
                        name=label,
                    )
                )
            if cpx_res["roots"]:
                fig_arg.add_trace(
                    go.Scatter(
                        x=[rt["real"] for rt in cpx_res["roots"]],
                        y=[rt["imag"] for rt in cpx_res["roots"]],
                        mode="markers",
                        marker=dict(size=10, color="#D97706", symbol="diamond"),
                        name="De Moivre Roots",
                    )
                )
            _apply_academic_plot_layout(fig_arg, "Argand Complex Plane", "Re(z)", "Im(z)")
            fig_arg.update_yaxes(scaleanchor="x", scaleratio=1)
            st.plotly_chart(fig_arg, use_container_width=True)

            cpx_table = pd.DataFrame(cpx_res["roots"] if cpx_res["roots"] else [r_obj])
            _download_csv(cpx_table, "complex_results.csv", key="dl_cpx_csv")
            with st.expander("View Step-by-Step Derivation"):
                for step in cpx_res["steps"]:
                    st.markdown(step)
        except Exception as exc:
            st.error(f"Complex Error: {exc}")

    # 2. 2D/3D Vector Operations
    with col_vec:
        st.subheader("2. 2D / 3D Vector Operations")
        if st.button("Sample", key="vec_load_sample"):
            st.session_state["vec_v1"] = "2, 3, 1"
            st.session_state["vec_v2"] = "1, -2, 4"

        if "vec_v1" not in st.session_state:
            st.session_state["vec_v1"] = "2, 3, 1"
            st.session_state["vec_v2"] = "1, -2, 4"

        v1_str = st.text_input("Vector v₁", key="vec_v1")
        v2_str = st.text_input("Vector v₂", key="vec_v2")

        try:
            vec_res = solve_vectors(v1_str, v2_str)
            vm1, vm2, vm3 = st.columns(3)
            vm1.metric("Dot (v₁·v₂)", f"{vec_res['dot_product']:.4g}")
            vm2.metric("Angle (°)", f"{vec_res['angle_deg']:.2f}°" if vec_res["angle_deg"] is not None else "N/A")
            vm3.metric("|v₁|, |v₂|", f"{vec_res['magnitude_v1']:.3g}, {vec_res['magnitude_v2']:.3g}")

            v1_3 = vec_res["v1"] if vec_res["dimension"] == 3 else vec_res["v1"] + [0.0]
            v2_3 = vec_res["v2"] if vec_res["dimension"] == 3 else vec_res["v2"] + [0.0]

            fig_vec = go.Figure()
            for label, coords, color in [
                ("v₁", v1_3, "#1E40AF"),
                ("v₂", v2_3, "#059669"),
                ("v₁ × v₂", vec_res["cross_product"] or [0, 0, 0], "#DC2626"),
            ]:
                fig_vec.add_trace(
                    go.Scatter3d(
                        x=[0, coords[0]],
                        y=[0, coords[1]],
                        z=[0, coords[2]],
                        mode="lines+markers",
                        line=dict(color=color, width=5),
                        marker=dict(size=4),
                        name=label,
                    )
                )
            fig_vec.update_layout(
                title="3D Vector & Cross-Product Space",
                template="plotly_white",
                margin=dict(l=10, r=10, t=65, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z"),
            )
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
            with st.expander("View Step-by-Step Derivation"):
                st.dataframe(vec_df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Vector Error: {exc}")

    st.divider()

    # 3. Base-N Converter
    st.subheader("3. Base-N Number System Converter")
    bc1, bc2, bc3 = st.columns([2, 1, 1])
    with bc3:
        st.write("")
        if st.button("Sample", key="base_load_sample", use_container_width=True):
            st.session_state["base_val"] = "2F"
            st.session_state["base_from"] = 16

    if "base_val" not in st.session_state:
        st.session_state["base_val"] = "101101"
        st.session_state["base_from"] = 2

    val_str = bc1.text_input("Number Value", key="base_val")
    from_base = bc2.selectbox("Source Base", [2, 8, 10, 16], key="base_from")

    try:
        base_res = convert_base(val_str, int(from_base))
        bm1, bm2, bm3, bm4 = st.columns(4)
        bm1.metric("BIN (2)", base_res["binary"])
        bm2.metric("OCT (8)", base_res["octal"])
        bm3.metric("DEC (10)", base_res["decimal"])
        bm4.metric("HEX (16)", base_res["hexadecimal"])

        _download_csv(base_res["positional_df"], "base_n_breakdown.csv", key="dl_base_csv")
        with st.expander("View Step-by-Step Derivation"):
            for step in base_res["steps"]:
                st.markdown(step)
            st.dataframe(base_res["positional_df"], use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Base-N Error: {exc}")

    st.divider()

    # 4. Statistical Outlier Profiler
    st.subheader("4. Statistical & Outlier Profiler")
    st_c1, st_c2, st_c3 = st.columns([2.2, 1.5, 1.0])
    with st_c3:
        st.write("")
        if st.button("Sample", key="stats_load_sample", use_container_width=True):
            st.session_state["stats_manual"] = (
                "12.1, 12.4, 11.9, 12.2, 12.5, 12.0, 12.3, 11.8, 12.6, 12.2, 18.9, 6.4"
            )

    if "stats_manual" not in st.session_state:
        st.session_state["stats_manual"] = (
            "12.1, 12.4, 11.9, 12.2, 12.5, 12.0, 12.3, 11.8, 12.6, 12.2, 18.9, 6.4"
        )

    with st_c1:
        manual_data = st.text_input("Manual Data Array (comma-separated)", key="stats_manual")
    with st_c2:
        stats_csv = st.file_uploader("Or Upload CSV", type=["csv"], key="stats_upload")

    try:
        if stats_csv is not None:
            up_df = pd.read_csv(stats_csv).select_dtypes(include=[np.number])
            if up_df.empty:
                raise ValueError("Uploaded CSV contains no numeric columns.")
            col_choice = st.selectbox("Select Numeric Column", list(up_df.columns), key="stats_col")
            data_vals = up_df[col_choice].dropna().to_numpy(dtype=float)
        else:
            data_vals = np.asarray(_parse_float_list(manual_data), dtype=float)

        st_res = analyze_statistics(data_vals)
        sm1, sm2, sm3, sm4, sm5 = st.columns(5)
        sm1.metric("Mean", f"{st_res['mean']:.4g}")
        sm2.metric("Median", f"{st_res['median']:.4g}")
        sm3.metric("Std Dev", f"{st_res['std_sample']:.4g}")
        sm4.metric("IQR", f"{st_res['iqr']:.4g}")
        sm5.metric("Outliers", str(len(st_res["outliers"])))

        col_stbl, col_splt = st.columns([1.0, 1.35])
        with col_stbl:
            st.dataframe(st_res["summary_df"], use_container_width=True, hide_index=True)
            _download_csv(st_res["summary_df"], "statistical_summary.csv", key="dl_stats_csv")
        with col_splt:
            fig_st = make_subplots(rows=2, cols=1, row_heights=[0.35, 0.65], shared_xaxes=True, vertical_spacing=0.08)
            fig_st.add_trace(
                go.Box(x=data_vals, name="IQR Box", marker_color="#DC2626", line_color="#1E40AF", boxpoints="outliers"),
                row=1,
                col=1,
            )
            fig_st.add_trace(
                go.Histogram(x=data_vals, name="Distribution", marker_color="#1E40AF", opacity=0.82),
                row=2,
                col=1,
            )
            fig_st.update_layout(
                title="Distribution Histogram & IQR Outlier Box Plot",
                template="plotly_white",
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                showlegend=False,
                margin=dict(l=40, r=20, t=65, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            )
            st.plotly_chart(fig_st, use_container_width=True)

        with st.expander("View Step-by-Step Derivation"):
            st.markdown(
                f"- **Tukey IQR Fences:** $[Q_1 - 1.5\\cdot\\text{{IQR}},\\; Q_3 + 1.5\\cdot\\text{{IQR}}] = "
                f"[{st_res['lower_fence']:.4g},\\; {st_res['upper_fence']:.4g}]$"
            )
            st.markdown(f"- **Detected Outliers:** `{st_res['outliers']}`")
            st.markdown(f"- **Modes:** `{st_res['modes'] or 'No repeated values'}`")
    except Exception as exc:
        st.error(f"Statistics Error: {exc}")


# ---------------------------------------------------------------------------
# Main 4-Tab Layout
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Linear Systems & Eigen",
        "Root Finding & Finance",
        "Differential Equations",
        "Scientific & Stats Suite",
    ]
)

with tab1:
    _render_tab_linear_algebra()

with tab2:
    _render_tab_root_finance()

with tab3:
    _render_tab_odes()

with tab4:
    _render_tab_scientific()
