"""Linear algebra solvers for the SIFI Calculator.

Includes analytical/numerical eigen-decomposition, iterative linear system
solvers (Jacobi and Gauss-Seidel) with spectral radius convergence diagnostics,
and Principal Component Analysis (PCA).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp


def _to_sympy_entry(value: Any) -> sp.Expr:
    """Convert a matrix entry into an exact SymPy expression when possible."""
    if isinstance(value, sp.Basic):
        return value
    if isinstance(value, (int, np.integer)):
        return sp.Integer(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError("Matrix entries must be finite numbers.")
        return sp.nsimplify(float(value), rational=True, tolerance=1e-10)
    return sp.sympify(str(value))


def _format_complex(z: complex | float, precision: int = 6) -> str:
    """Format a real or complex number cleanly for display."""
    c = complex(z)
    if abs(c.imag) < 1e-10:
        val = 0.0 if abs(c.real) < 1e-12 else c.real
        return f"{val:.{precision}g}"
    sign = "+" if c.imag >= 0 else "-"
    return f"{c.real:.{precision}g} {sign} {abs(c.imag):.{precision}g}i"


def _format_charpoly_numeric(coeffs: np.ndarray) -> str:
    """Format numerical characteristic polynomial coefficients into LaTeX."""
    degree = len(coeffs) - 1
    terms: list[str] = []
    for idx, coeff in enumerate(coeffs):
        power = degree - idx
        if abs(coeff) < 1e-12:
            continue
        c_val = float(coeff)
        sign = "-" if c_val < 0 else "+"
        mag = abs(c_val)
        coeff_str = "" if (power > 0 and abs(mag - 1.0) < 1e-9) else f"{mag:.4g}"
        if power == 0:
            var_str = ""
        elif power == 1:
            var_str = r"\lambda"
        else:
            var_str = rf"\lambda^{{{power}}}"
        term_body = f"{coeff_str}{var_str}"
        if not terms:
            terms.append(f"-{term_body}" if c_val < 0 else term_body)
        else:
            terms.append(f" {sign} {term_body}")
    return "".join(terms) + " = 0" if terms else "0 = 0"


def _validate_square_matrix(matrix: Sequence[Sequence[Any]] | np.ndarray) -> np.ndarray:
    """Validate and convert input into a square 2D float NumPy array."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[0] != arr.shape[1]:
        raise ValueError("Input must be a non-empty square 2D matrix.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Matrix entries must be finite real numbers.")
    return arr.copy()


@st.cache_data
def solve_eigen(matrix: Sequence[Sequence[Any]] | np.ndarray) -> dict[str, Any]:
    """Compute eigenvalues and eigenvectors with formatted derivation steps.

    Uses exact symbolic computation via SymPy for matrices up to 3x3 and
    numerical decomposition via NumPy for larger matrices.
    """
    raw_arr = np.asarray(matrix)
    if raw_arr.ndim != 2 or raw_arr.shape[0] == 0 or raw_arr.shape[0] != raw_arr.shape[1]:
        raise ValueError("Input must be a non-empty square 2D matrix.")

    n = raw_arr.shape[0]
    steps: list[str] = []

    if n <= 3:
        sym_mat = sp.Matrix([[_to_sympy_entry(raw_arr[i, j]) for j in range(n)] for i in range(n)])
        num_arr = np.array(sym_mat.evalf(), dtype=float)
        if not np.all(np.isfinite(num_arr)):
            raise ValueError("Matrix entries must evaluate to finite real numbers.")
        det_num = float(np.linalg.det(num_arr))
        trace_num = float(np.trace(num_arr))
        rank_num = int(np.linalg.matrix_rank(num_arr))

        lam = sp.Symbol("lambda")
        char_mat = sym_mat - lam * sp.eye(n)
        char_poly = sp.factor(sp.expand(char_mat.det()))

        steps.append(f"**Step 1 — Input Matrix ($A$):** $${sp.latex(sym_mat)}$$")
        steps.append(
            f"**Step 2 — Matrix Invariants:** "
            f"$\\operatorname{{tr}}(A) = {sp.latex(sym_mat.trace())}$, "
            f"$\\det(A) = {sp.latex(sym_mat.det())}$, "
            f"$\\operatorname{{rank}}(A) = {int(sym_mat.rank())}$"
        )
        steps.append(
            f"**Step 3 — Characteristic Equation $\\det(A - \\lambda I) = 0$:** "
            f"$${sp.latex(char_poly)} = 0$$"
        )

        eigenvects = sym_mat.eigenvects()
        eigenpairs: list[dict[str, Any]] = []
        eigenvalues_numeric: list[complex] = []
        eigenvectors_numeric: list[list[complex]] = []

        for idx, (eigval, mult, vects) in enumerate(eigenvects, start=1):
            eigval_simp = sp.simplify(eigval)
            eigval_num = complex(eigval_simp.evalf())
            vects_latex: list[str] = []
            vects_num: list[list[complex]] = []

            for v in vects:
                v_simp = sp.simplify(v)
                vects_latex.append(sp.latex(v_simp))
                v_num = [complex(entry.evalf()) for entry in v_simp]
                vects_num.append(v_num)
                eigenvalues_numeric.append(eigval_num)
                eigenvectors_numeric.append(v_num)

            steps.append(
                f"**Step {3 + idx} — Eigenpair for $\\lambda_{idx} = {sp.latex(eigval_simp)}$ "
                f"(algebraic multiplicity {mult}):** Solve $(A - \\lambda_{idx} I)\\mathbf{{v}} = \\mathbf{{0}}$ "
                f"$\\implies$ basis $\\left\\{{{', '.join(vects_latex)}\\right\\}}$."
            )

            eigenpairs.append(
                {
                    "eigenvalue_latex": sp.latex(eigval_simp),
                    "eigenvalue_numeric": eigval_num,
                    "eigenvalue_display": _format_complex(eigval_num),
                    "multiplicity": int(mult),
                    "geometric_multiplicity": len(vects),
                    "eigenvectors_latex": vects_latex,
                    "eigenvectors_numeric": vects_num,
                }
            )

        return {
            "mode": "analytical",
            "shape": (n, n),
            "determinant": det_num,
            "trace": trace_num,
            "rank": rank_num,
            "characteristic_polynomial_latex": f"{sp.latex(char_poly)} = 0",
            "eigenpairs": eigenpairs,
            "eigenvalues_numeric": eigenvalues_numeric,
            "eigenvectors_numeric": eigenvectors_numeric,
            "steps": steps,
        }

    # Numerical eigendecomposition for matrices larger than 3x3
    num_arr = np.asarray(matrix, dtype=float).copy()
    if not np.all(np.isfinite(num_arr)):
        raise ValueError("Matrix entries must be finite numbers.")

    det_num = float(np.linalg.det(num_arr))
    trace_num = float(np.trace(num_arr))
    rank_num = int(np.linalg.matrix_rank(num_arr))

    eigvals, eigvecs = np.linalg.eig(num_arr)
    order = np.argsort(-np.abs(eigvals))
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    char_poly_latex = _format_charpoly_numeric(np.poly(num_arr))

    steps.append(
        f"**Step 1 — Input Matrix ($A \\in \\mathbb{{R}}^{{{n} \\times {n}}}$):** "
        f"Matrix size exceeds $3 \\times 3$; switching to numerical QR/Schur eigen-solver (`numpy.linalg.eig`)."
    )
    steps.append(
        f"**Step 2 — Matrix Invariants:** "
        f"$\\operatorname{{tr}}(A) = {trace_num:.6g}$, "
        f"$\\det(A) = {det_num:.6g}$, "
        f"$\\operatorname{{rank}}(A) = {rank_num}$"
    )
    steps.append(f"**Step 3 — Numerical Characteristic Polynomial:** $${char_poly_latex}$$")

    eigenpairs = []
    eigenvalues_numeric = []
    eigenvectors_numeric = []

    for idx in range(n):
        val = complex(eigvals[idx])
        vec = [complex(x) for x in eigvecs[:, idx]]
        vec_latex = r"\begin{bmatrix}" + r" \\ ".join(_format_complex(x, 4) for x in vec) + r"\end{bmatrix}"
        val_display = _format_complex(val)
        steps.append(
            f"**Step {4 + idx} — Mode {idx + 1}:** "
            f"$\\lambda_{{{idx + 1}}} \\approx {val_display}$, "
            f"$\\mathbf{{v}}_{{{idx + 1}}} \\approx {vec_latex}$"
        )
        eigenvalues_numeric.append(val)
        eigenvectors_numeric.append(vec)
        eigenpairs.append(
            {
                "eigenvalue_latex": val_display,
                "eigenvalue_numeric": val,
                "eigenvalue_display": val_display,
                "multiplicity": 1,
                "geometric_multiplicity": 1,
                "eigenvectors_latex": [vec_latex],
                "eigenvectors_numeric": [vec],
            }
        )

    return {
        "mode": "numerical",
        "shape": (n, n),
        "determinant": det_num,
        "trace": trace_num,
        "rank": rank_num,
        "characteristic_polynomial_latex": char_poly_latex,
        "eigenpairs": eigenpairs,
        "eigenvalues_numeric": eigenvalues_numeric,
        "eigenvectors_numeric": eigenvectors_numeric,
        "steps": steps,
    }


def _check_diagonal_dominance(A: np.ndarray) -> tuple[bool, list[dict[str, Any]]]:
    """Check strict row-wise diagonal dominance for matrix A."""
    n = A.shape[0]
    report: list[dict[str, Any]] = []
    all_dominant = True
    for i in range(n):
        diag = abs(float(A[i, i]))
        off_diag_sum = float(np.sum(np.abs(A[i, :])) - diag)
        strict = diag > off_diag_sum
        if not strict:
            all_dominant = False
        report.append(
            {
                "row": i + 1,
                "diagonal": diag,
                "off_diagonal_sum": off_diag_sum,
                "strictly_dominant": strict,
            }
        )
    return all_dominant, report


def _compute_iteration_spectral_radius(A: np.ndarray, method: str) -> float:
    """Compute the spectral radius rho(T) of the Jacobi or Gauss-Seidel iteration matrix."""
    n = A.shape[0]
    if method == "jacobi":
        d_inv = np.diag(1.0 / np.diag(A))
        t_mat = np.eye(n) - d_inv @ A
    else:
        # A = (D + L_strict) + U_strict  =>  T_GS = -(D + L_strict)^(-1) * U_strict
        dl = np.tril(A)
        u_strict = np.triu(A, k=1)
        t_mat = -np.linalg.solve(dl, u_strict)
    eigvals = np.linalg.eigvals(t_mat)
    return float(np.max(np.abs(eigvals)))


@st.cache_data
def solve_iterative_system(
    A: Sequence[Sequence[float]] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    method: str = "gauss_seidel",
    tol: float = 1e-6,
    max_iter: int = 100,
) -> dict[str, Any]:
    """Solve Ax = b using Jacobi or Gauss-Seidel iteration.

    Returns the solution vector, spectral radius convergence diagnostics,
    diagonal dominance report, and an iteration-by-iteration DataFrame.
    """
    A_arr = _validate_square_matrix(A)
    b_arr = np.asarray(b, dtype=float).reshape(-1).copy()
    n = A_arr.shape[0]

    if b_arr.shape[0] != n:
        raise ValueError(f"Dimension mismatch: A is {n}x{n}, but b has length {b_arr.shape[0]}.")
    if not np.all(np.isfinite(b_arr)):
        raise ValueError("Right-hand side vector b must contain finite real numbers.")
    if tol <= 0:
        raise ValueError("Tolerance must be strictly positive.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    norm_method = method.strip().lower().replace("-", "_")
    if norm_method not in {"jacobi", "gauss_seidel"}:
        raise ValueError("method must be 'jacobi' or 'gauss_seidel'.")

    is_diag_dom, dom_report = _check_diagonal_dominance(A_arr)

    zero_diag = [i + 1 for i in range(n) if abs(A_arr[i, i]) < 1e-15]
    if zero_diag:
        return {
            "solution": np.zeros(n, dtype=float).tolist(),
            "converged": False,
            "iterations": 0,
            "method": norm_method,
            "spectral_radius": float("inf"),
            "spectral_convergent": False,
            "is_diagonally_dominant": is_diag_dom,
            "diagonal_dominance_report": dom_report,
            "residual_norm": float("inf"),
            "iterations_df": pd.DataFrame(),
            "message": (
                f"Zero diagonal entry at row(s) {zero_diag}. "
                "Reorder rows or pivot before running iterative methods."
            ),
        }

    spectral_radius = _compute_iteration_spectral_radius(A_arr, norm_method)
    spectral_convergent = spectral_radius < 1.0

    x = np.zeros(n, dtype=float)
    records: list[dict[str, float | int]] = []
    converged = False
    diverged = False

    for k in range(1, max_iter + 1):
        x_prev = x.copy()
        if norm_method == "jacobi":
            x_next = np.zeros(n, dtype=float)
            for i in range(n):
                sigma = float(np.dot(A_arr[i, :], x_prev) - A_arr[i, i] * x_prev[i])
                x_next[i] = (b_arr[i] - sigma) / A_arr[i, i]
            x = x_next
        else:
            for i in range(n):
                sigma = float(np.dot(A_arr[i, :], x) - A_arr[i, i] * x[i])
                x[i] = (b_arr[i] - sigma) / A_arr[i, i]

        if not np.all(np.isfinite(x)) or float(np.linalg.norm(x, ord=np.inf)) > 1e15:
            diverged = True
            break

        abs_err = float(np.linalg.norm(x - x_prev, ord=np.inf))
        x_norm = float(np.linalg.norm(x, ord=np.inf))
        rel_err = abs_err / x_norm if x_norm > 1e-15 else abs_err
        res_norm = float(np.linalg.norm(A_arr @ x - b_arr, ord=np.inf))

        row_record: dict[str, float | int] = {"Iteration": k}
        for i in range(n):
            row_record[f"x_{i + 1}"] = float(x[i])
        row_record["Abs Error"] = abs_err
        row_record["Relative Error"] = rel_err
        row_record["Residual Norm"] = res_norm
        records.append(row_record)

        if rel_err < tol:
            converged = True
            break

    iterations_df = pd.DataFrame(records)
    final_residual = float(np.linalg.norm(A_arr @ x - b_arr, ord=np.inf)) if not diverged else float("inf")

    if converged:
        msg = f"Converged in {len(records)} iterations (spectral radius ρ = {spectral_radius:.6f})."
    elif diverged:
        msg = (
            f"Iteration diverged (spectral radius ρ = {spectral_radius:.6f} >= 1). "
            "System is not convergent under this splitting."
        )
    else:
        msg = (
            f"Reached max_iter={max_iter} without meeting tol={tol:.1e} "
            f"(spectral radius ρ = {spectral_radius:.6f})."
        )

    return {
        "solution": x.tolist(),
        "converged": converged,
        "iterations": len(records),
        "method": norm_method,
        "spectral_radius": spectral_radius,
        "spectral_convergent": spectral_convergent,
        "is_diagonally_dominant": is_diag_dom,
        "diagonal_dominance_report": dom_report,
        "residual_norm": final_residual,
        "iterations_df": iterations_df,
        "message": msg,
    }


@st.cache_data
def run_pca(df: pd.DataFrame) -> dict[str, Any]:
    """Perform Principal Component Analysis (PCA) on a numeric DataFrame.

    Standardizes features (zero mean, unit sample variance), computes covariance
    eigenvalues and eigenvectors, and returns explained variance ratios,
    principal component loadings, and projected component scores.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a Pandas DataFrame.")

    numeric_df = df.select_dtypes(include=[np.number]).dropna(axis=0, how="any")
    if numeric_df.empty or numeric_df.shape[1] == 0:
        raise ValueError("DataFrame must contain at least one numeric column with valid rows.")
    if numeric_df.shape[0] < 2:
        raise ValueError("PCA requires at least 2 complete observations.")

    feature_names = list(numeric_df.columns)
    X = numeric_df.to_numpy(dtype=float, copy=True)

    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0, ddof=1)
    safe_stds = np.where(stds < 1e-15, 1.0, stds)
    Z = (X - means) / safe_stds

    cov_matrix = np.atleast_2d(np.cov(Z, rowvar=False, ddof=1))
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # Sort eigenvalues/eigenvectors in descending order of variance explained
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]

    # Deterministic sign convention: largest magnitude element per component is positive
    for col in range(eigenvectors.shape[1]):
        max_idx = int(np.argmax(np.abs(eigenvectors[:, col])))
        if eigenvectors[max_idx, col] < 0:
            eigenvectors[:, col] *= -1.0

    total_var = float(np.sum(eigenvalues))
    if total_var > 0:
        explained_variance_ratio = eigenvalues / total_var
    else:
        explained_variance_ratio = np.zeros_like(eigenvalues)
    cumulative_variance_ratio = np.cumsum(explained_variance_ratio)

    pc_labels = [f"PC{i + 1}" for i in range(len(feature_names))]
    scores = Z @ eigenvectors

    # Loadings table: rows = features, columns = principal components
    loadings_df = pd.DataFrame(eigenvectors, index=feature_names, columns=pc_labels)
    scores_df = pd.DataFrame(scores, index=numeric_df.index, columns=pc_labels)
    variance_df = pd.DataFrame(
        {
            "Component": pc_labels,
            "Eigenvalue": eigenvalues,
            "Explained Variance Ratio": explained_variance_ratio,
            "Cumulative Variance Ratio": cumulative_variance_ratio,
        }
    )
    standardized_df = pd.DataFrame(Z, index=numeric_df.index, columns=feature_names)

    return {
        "feature_names": feature_names,
        "n_samples": int(numeric_df.shape[0]),
        "n_features": int(numeric_df.shape[1]),
        "eigenvalues": eigenvalues.tolist(),
        "explained_variance_ratio": explained_variance_ratio.tolist(),
        "cumulative_variance_ratio": cumulative_variance_ratio.tolist(),
        "principal_components": eigenvectors.T.tolist(),
        "loadings_df": loadings_df,
        "scores_df": scores_df,
        "variance_df": variance_df,
        "standardized_df": standardized_df,
        "covariance_matrix": cov_matrix.tolist(),
    }


@st.cache_data
def solve_dc_power_grid(
    conductance_matrix: Sequence[Sequence[float]] | np.ndarray,
    rhs_vector: Sequence[float] | np.ndarray,
    slack_voltage: float = 400.0,
    method: str = "gauss_seidel",
    tol: float = 1e-6,
    max_iter: int = 100,
) -> dict[str, Any]:
    """Solve DC microgrid nodal bus voltages (Volts) and resistive losses (kW).

    Uses iterative splitting (Gauss-Seidel / Jacobi) on G * V = b, deriving
    inter-bus line losses P_ij = g_ij * (V_i - V_j)^2 and slack feeder losses
    from excess diagonal conductance g_i_slack = G_ii - sum_{j!=i} |G_ij|.
    """
    res = solve_iterative_system(conductance_matrix, rhs_vector, method=method, tol=tol, max_iter=max_iter)
    G_arr = _validate_square_matrix(conductance_matrix)
    voltages = np.asarray(res["solution"], dtype=float)
    n = G_arr.shape[0]

    branch_losses_kw = 0.0
    feeder_losses_kw = 0.0
    branch_rows: list[dict[str, Any]] = []

    for i in range(n):
        off_diag_abs = float(np.sum(np.abs(G_arr[i, :])) - abs(G_arr[i, i]))
        g_slack = max(0.0, float(G_arr[i, i]) - off_diag_abs)
        p_feeder_kw = (g_slack * (float(slack_voltage) - voltages[i]) ** 2) / 1000.0
        feeder_losses_kw += p_feeder_kw

        for j in range(i + 1, n):
            g_ij = max(0.0, -0.5 * (float(G_arr[i, j]) + float(G_arr[j, i])))
            if g_ij > 1e-12:
                loss_kw = (g_ij * (voltages[i] - voltages[j]) ** 2) / 1000.0
                branch_losses_kw += loss_kw
                branch_rows.append(
                    {
                        "Line": f"Bus {i + 1} – Bus {j + 1}",
                        "Conductance (S)": g_ij,
                        "Voltage Drop (V)": abs(float(voltages[i] - voltages[j])),
                        "Power Loss (kW)": loss_kw,
                    }
                )

    bus_rows = [
        {
            "Bus": f"Bus {i + 1}",
            "Voltage (V)": float(voltages[i]),
            "Deviation from Nominal (%)": ((float(voltages[i]) - float(slack_voltage)) / float(slack_voltage)) * 100.0
            if abs(slack_voltage) > 1e-12
            else 0.0,
        }
        for i in range(n)
    ]

    total_loss_kw = branch_losses_kw + feeder_losses_kw
    return {
        **res,
        "slack_voltage": float(slack_voltage),
        "bus_voltages": voltages.tolist(),
        "bus_df": pd.DataFrame(bus_rows),
        "branch_df": pd.DataFrame(branch_rows),
        "branch_losses_kw": float(branch_losses_kw),
        "feeder_losses_kw": float(feeder_losses_kw),
        "total_loss_kw": float(total_loss_kw),
        "min_bus_voltage": float(np.min(voltages)),
        "max_voltage_drop_pct": float(
            np.max(np.abs(voltages - float(slack_voltage)) / abs(float(slack_voltage)) * 100.0)
            if abs(slack_voltage) > 1e-12
            else 0.0
        ),
    }
