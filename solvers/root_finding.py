"""Root-finding, financial/quantitative equations, and inequality solvers."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp
from scipy import optimize, stats
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _build_local_dict(var_symbol: sp.Symbol) -> dict[str, Any]:
    """Provide safe mathematical symbols and functions for SymPy parsing."""
    return {
        str(var_symbol): var_symbol,
        "x": var_symbol,
        "e": sp.E,
        "E": sp.E,
        "pi": sp.pi,
        "ln": sp.log,
        "log": sp.log,
        "sqrt": sp.sqrt,
        "abs": sp.Abs,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "exp": sp.exp,
    }


def _parse_single_var_expr(expr_str: str) -> tuple[sp.Expr, sp.Symbol]:
    """Parse an algebraic/transcendental string into a SymPy expression."""
    cleaned = expr_str.strip()
    if not cleaned:
        raise ValueError("Expression string cannot be empty.")
    if "=" in cleaned and not any(op in cleaned for op in ("<=", ">=", "==")):
        lhs_str, rhs_str = cleaned.split("=", 1)
        cleaned = f"({lhs_str}) - ({rhs_str})"

    x_sym = sp.Symbol("x", real=True)
    expr = parse_expr(cleaned, local_dict=_build_local_dict(x_sym), transformations=_TRANSFORMS)
    free = sorted(expr.free_symbols, key=lambda s: s.name)
    if len(free) > 1:
        names = ", ".join(s.name for s in free)
        raise ValueError(f"Expected a single-variable expression, found symbols: {names}")
    var = free[0] if free else x_sym
    return expr, var


@st.cache_data
def solve_root(
    expr_str: str,
    method: str = "newton",
    x0: float = 1.0,
    a: float = 0.0,
    b: float = 2.0,
    tol: float = 1e-6,
    max_iter: int = 50,
) -> dict[str, Any]:
    """Solve f(x) = 0 using Newton-Raphson or Bisection via SymPy lambdify.

    Returns the approximate root, symbolic expressions in LaTeX, convergence
    metadata, and an iteration DataFrame (Iteration, x_n, f(x_n), Error).
    """
    if tol <= 0:
        raise ValueError("Tolerance must be strictly positive.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    norm_method = method.strip().lower().replace("-", "_")
    if norm_method in {"newton", "newton_raphson"}:
        norm_method = "newton"
    elif norm_method != "bisection":
        raise ValueError("method must be 'newton' or 'bisection'.")

    expr, var = _parse_single_var_expr(expr_str)
    deriv_expr = sp.diff(expr, var)

    f_num = sp.lambdify(var, expr, modules=["numpy"])
    df_num = sp.lambdify(var, deriv_expr, modules=["numpy"])

    def eval_f(val: float) -> float:
        res = float(np.real(f_num(val)))
        if not math.isfinite(res):
            raise ValueError(f"f({val}) is non-finite.")
        return res

    def eval_df(val: float) -> float:
        res = float(np.real(df_num(val)))
        if not math.isfinite(res):
            raise ValueError(f"f'({val}) is non-finite.")
        return res

    records: list[dict[str, float | int]] = []
    converged = False
    root: float | None = None
    message = ""

    if norm_method == "newton":
        x_curr = float(x0)
        try:
            for k in range(1, max_iter + 1):
                fx = eval_f(x_curr)
                dfx = eval_df(x_curr)
                if abs(dfx) < 1e-15:
                    message = f"Zero derivative f'({x_curr:.6g}) ≈ 0 at iteration {k}; Newton-Raphson stopped."
                    root = x_curr
                    break

                x_next = x_curr - fx / dfx
                fx_next = eval_f(x_next)
                err = abs(x_next - x_curr)

                records.append(
                    {
                        "Iteration": k,
                        "x_n": x_next,
                        "f(x_n)": fx_next,
                        "Error": err,
                    }
                )

                x_curr = x_next
                if err < tol or abs(fx_next) < tol:
                    converged = True
                    root = x_curr
                    message = f"Newton-Raphson converged to x = {root:.8g} in {k} iterations."
                    break
            else:
                root = x_curr
                message = f"Reached max_iter={max_iter} without meeting tolerance {tol:.1e}."
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            message = f"Evaluation failed during Newton-Raphson: {exc}"
    else:
        left, right = float(a), float(b)
        if left >= right:
            raise ValueError("For bisection, interval must satisfy a < b.")
        try:
            fa = eval_f(left)
            fb = eval_f(right)
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            return {
                "root": None,
                "converged": False,
                "iterations": 0,
                "method": norm_method,
                "expr_latex": sp.latex(expr),
                "derivative_latex": sp.latex(deriv_expr),
                "f_at_root": None,
                "iterations_df": pd.DataFrame(columns=["Iteration", "x_n", "f(x_n)", "Error"]),
                "message": f"Failed to evaluate endpoints: {exc}",
            }

        if abs(fa) < tol:
            records.append({"Iteration": 1, "x_n": left, "f(x_n)": fa, "Error": 0.0})
            root, converged = left, True
            message = f"Left endpoint a = {left} is already a root."
        elif abs(fb) < tol:
            records.append({"Iteration": 1, "x_n": right, "f(x_n)": fb, "Error": 0.0})
            root, converged = right, True
            message = f"Right endpoint b = {right} is already a root."
        elif fa * fb > 0:
            message = (
                f"Bisection requires opposite signs at endpoints: "
                f"f({left}) = {fa:.6g}, f({right}) = {fb:.6g}."
            )
        else:
            for k in range(1, max_iter + 1):
                mid = 0.5 * (left + right)
                fm = eval_f(mid)
                err = 0.5 * (right - left)
                records.append(
                    {
                        "Iteration": k,
                        "x_n": mid,
                        "f(x_n)": fm,
                        "Error": err,
                    }
                )
                if err < tol or abs(fm) < tol:
                    converged = True
                    root = mid
                    message = f"Bisection converged to x = {root:.8g} in {k} iterations."
                    break
                if fa * fm < 0:
                    right = mid
                    fb = fm
                else:
                    left = mid
                    fa = fm
            else:
                root = 0.5 * (left + right)
                message = f"Reached max_iter={max_iter} without meeting tolerance {tol:.1e}."

    iterations_df = pd.DataFrame(records, columns=["Iteration", "x_n", "f(x_n)", "Error"])
    f_at_root = eval_f(root) if root is not None else None

    return {
        "root": root,
        "converged": converged,
        "iterations": len(records),
        "method": norm_method,
        "expr_latex": sp.latex(expr),
        "derivative_latex": sp.latex(deriv_expr),
        "f_at_root": f_at_root,
        "iterations_df": iterations_df,
        "message": message,
    }


@st.cache_data
def solve_irr(cash_flows: Sequence[float], discount_rate: float = 0.12) -> dict[str, Any]:
    """Compute Internal Rate of Return (IRR), NPV at discount_rate, and Payback Period.

    Uses Newton-Raphson with analytical derivative and falls back to Brent's
    method when needed, returning IRR (%), NPV (₹), Payback, and NPV curve data.
    """
    cf = np.asarray(cash_flows, dtype=float).reshape(-1)
    if cf.size < 2:
        raise ValueError("IRR requires at least two cash flows (initial outlay and future flow).")
    if not np.all(np.isfinite(cf)):
        raise ValueError("All cash flows must be finite numbers.")
    if discount_rate <= -0.99:
        raise ValueError("Discount rate must be greater than -99%.")

    non_zero = cf[cf != 0.0]
    has_sign_change = non_zero.size >= 2 and (np.any(non_zero > 0) and np.any(non_zero < 0))

    periods = np.arange(cf.size, dtype=float)

    def npv(rate: float) -> float:
        return float(np.sum(cf / np.power(1.0 + rate, periods)))

    def d_npv(rate: float) -> float:
        if cf.size <= 1:
            return 0.0
        return float(np.sum(-periods[1:] * cf[1:] / np.power(1.0 + rate, periods[1:] + 1.0)))

    irr_val: float | None = None
    converged = False
    method_used = "newton_raphson"
    message = ""

    if not has_sign_change:
        message = "No sign change in cash flows; a real Internal Rate of Return does not exist."
    else:
        # Attempt Newton-Raphson starting from 10%
        r = 0.1
        for _ in range(100):
            val = npv(r)
            if abs(val) < 1e-10:
                irr_val = r
                converged = True
                break
            deriv = d_npv(r)
            if abs(deriv) < 1e-14:
                break
            r_next = r - val / deriv
            if not math.isfinite(r_next) or r_next <= -0.999 or r_next > 100.0:
                break
            if abs(r_next - r) < 1e-10:
                irr_val = r_next
                converged = True
                break
            r = r_next

        # Fallback to Brent's method across a fine rate grid
        if not converged:
            method_used = "brentq"
            grid = np.concatenate(
                [
                    np.linspace(-0.95, 0.5, 200),
                    np.linspace(0.51, 10.0, 200),
                ]
            )
            vals = [npv(float(g)) for g in grid]
            bracket: tuple[float, float] | None = None
            for i in range(len(grid) - 1):
                if vals[i] == 0.0:
                    irr_val = float(grid[i])
                    converged = True
                    break
                if vals[i] * vals[i + 1] < 0:
                    bracket = (float(grid[i]), float(grid[i + 1]))
                    break
            if not converged and bracket is not None:
                irr_val = float(optimize.brentq(npv, bracket[0], bracket[1], xtol=1e-10, maxiter=200))
                converged = True

        if converged and irr_val is not None:
            message = f"IRR = {irr_val * 100:.4f}% (computed via {method_used})."
        else:
            message = "Could not locate a real IRR in (-95%, 1000%)."

    # Build NPV curve for visualization
    min_rate = -0.5
    max_rate = 0.5
    if irr_val is not None and math.isfinite(irr_val):
        min_rate = max(-0.9, min(-0.5, irr_val - 0.25))
        max_rate = min(10.0, max(0.5, irr_val + 0.25))

    rates = np.linspace(min_rate, max_rate, 120)
    npv_curve_df = pd.DataFrame(
        {
            "Discount Rate (%)": rates * 100.0,
            "NPV": [npv(float(rate)) for rate in rates],
        }
    )

    # Capital budgeting schedule: NPV at chosen discount_rate & Simple/Discounted Payback
    npv_at_rate = npv(float(discount_rate))
    discounted_cfs = cf / np.power(1.0 + float(discount_rate), periods)
    cum_cf = np.cumsum(cf)
    cum_dcf = np.cumsum(discounted_cfs)

    def _compute_payback(cum_series: np.ndarray, flow_series: np.ndarray) -> float | None:
        if cum_series[0] >= 0:
            return 0.0
        for idx in range(1, len(cum_series)):
            if cum_series[idx] >= 0:
                prev_cum = float(cum_series[idx - 1])
                curr_flow = float(flow_series[idx])
                frac = (-prev_cum / curr_flow) if abs(curr_flow) > 1e-12 else 0.0
                return float((idx - 1) + max(0.0, min(1.0, frac)))
        return None

    simple_payback = _compute_payback(cum_cf, cf)
    discounted_payback = _compute_payback(cum_dcf, discounted_cfs)

    schedule_df = pd.DataFrame(
        {
            "Year": periods.astype(int),
            "Cash Flow (₹)": cf,
            "Cumulative CF (₹)": cum_cf,
            "Discounted CF (₹)": discounted_cfs,
            "Cumulative DCF (₹)": cum_dcf,
        }
    )

    return {
        "irr": irr_val,
        "irr_percent": irr_val * 100.0 if irr_val is not None else None,
        "converged": converged,
        "method_used": method_used,
        "npv_at_irr": npv(irr_val) if irr_val is not None else None,
        "discount_rate": float(discount_rate),
        "npv_at_discount_rate": npv_at_rate,
        "simple_payback_years": simple_payback,
        "discounted_payback_years": discounted_payback,
        "schedule_df": schedule_df,
        "npv_curve_df": npv_curve_df,
        "message": message,
    }


def _bs_price_and_greeks(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str
) -> dict[str, float]:
    """Compute European Black-Scholes option price and Greeks."""
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = math.exp(-r * T)

    pdf_d1 = float(stats.norm.pdf(d1))
    if option_type == "call":
        cdf_d1 = float(stats.norm.cdf(d1))
        cdf_d2 = float(stats.norm.cdf(d2))
        price = S * cdf_d1 - K * disc * cdf_d2
        delta = cdf_d1
        theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * K * disc * cdf_d2
    else:
        cdf_neg_d1 = float(stats.norm.cdf(-d1))
        cdf_neg_d2 = float(stats.norm.cdf(-d2))
        price = K * disc * cdf_neg_d2 - S * cdf_neg_d1
        delta = cdf_neg_d1 - 1.0
        theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * K * disc * cdf_neg_d2

    vega = S * pdf_d1 * sqrt_t
    gamma = pdf_d1 / (S * sigma * sqrt_t)

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
    }


@st.cache_data
def solve_implied_vol(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
) -> dict[str, Any]:
    """Solve Black-Scholes implied volatility using Newton-Raphson with Brent fallback."""
    opt = option_type.strip().lower()
    if opt not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'.")
    if market_price <= 0 or S <= 0 or K <= 0 or T <= 0:
        raise ValueError("market_price, S, K, and T must all be strictly positive.")

    disc_k = K * math.exp(-r * T)
    if opt == "call":
        lower_bound = max(0.0, S - disc_k)
        upper_bound = S
    else:
        lower_bound = max(0.0, disc_k - S)
        upper_bound = disc_k

    if market_price <= lower_bound or market_price >= upper_bound:
        return {
            "implied_volatility": None,
            "implied_volatility_percent": None,
            "converged": False,
            "method_used": "none",
            "bs_price": None,
            "pricing_error": None,
            "greeks": None,
            "message": (
                f"Market price {market_price:.4f} violates European {opt} no-arbitrage bounds "
                f"({lower_bound:.4f}, {upper_bound:.4f})."
            ),
        }

    # Brenner-Subrahmanyam initial guess clamped to a safe range
    sigma = min(max(math.sqrt(2.0 * math.pi / T) * (market_price / S), 0.05), 2.0)
    converged = False
    method_used = "newton_raphson"

    for _ in range(100):
        bs = _bs_price_and_greeks(S, K, T, r, sigma, opt)
        diff = bs["price"] - market_price
        if abs(diff) < 1e-8:
            converged = True
            break
        vega = bs["vega"]
        if vega < 1e-10:
            break
        sigma_next = sigma - diff / vega
        if not math.isfinite(sigma_next) or sigma_next <= 1e-6 or sigma_next > 10.0:
            break
        if abs(sigma_next - sigma) < 1e-8:
            sigma = sigma_next
            converged = True
            break
        sigma = sigma_next

    if not converged:
        method_used = "brentq"

        def objective(vol: float) -> float:
            return _bs_price_and_greeks(S, K, T, r, vol, opt)["price"] - market_price

        sigma = float(optimize.brentq(objective, 1e-6, 10.0, xtol=1e-9, maxiter=200))
        converged = True

    final_bs = _bs_price_and_greeks(S, K, T, r, sigma, opt)
    return {
        "implied_volatility": float(sigma),
        "implied_volatility_percent": float(sigma * 100.0),
        "converged": converged,
        "method_used": method_used,
        "bs_price": float(final_bs["price"]),
        "pricing_error": float(abs(final_bs["price"] - market_price)),
        "greeks": {
            "delta": final_bs["delta"],
            "gamma": final_bs["gamma"],
            "vega": final_bs["vega"],
            "theta": final_bs["theta"],
        },
        "message": f"Implied volatility σ = {sigma * 100:.4f}% (solved via {method_used}).",
    }


def _format_sympy_set(sol_set: sp.Set) -> str:
    """Format a SymPy Set into readable Unicode interval notation."""
    if sol_set is sp.EmptySet:
        return "∅ (No Solution)"
    if sol_set is sp.Reals:
        return "(-∞, +∞)"

    def fmt_bound(val: sp.Basic) -> str:
        if val is sp.oo:
            return "+∞"
        if val is -sp.oo:
            return "-∞"
        return str(sp.simplify(val))

    def fmt_interval(iv: sp.Interval) -> str:
        l_br = "(" if iv.left_open else "["
        r_br = ")" if iv.right_open else "]"
        return f"{l_br}{fmt_bound(iv.start)}, {fmt_bound(iv.end)}{r_br}"

    if isinstance(sol_set, sp.Interval):
        return fmt_interval(sol_set)
    if isinstance(sol_set, sp.FiniteSet):
        items = ", ".join(str(sp.simplify(x)) for x in sorted(sol_set, key=lambda v: float(v.evalf())))
        return f"{{{items}}}"
    if isinstance(sol_set, sp.Union):
        parts = [_format_sympy_set(arg) for arg in sol_set.args]
        return " ∪ ".join(parts)
    return str(sol_set)


def _extract_interval_records(sol_set: sp.Set) -> list[dict[str, Any]]:
    """Convert a SymPy Set into structured interval bounds for plotting."""
    if sol_set is sp.EmptySet:
        return []
    components = sol_set.args if isinstance(sol_set, sp.Union) else (sol_set,)
    records: list[dict[str, Any]] = []
    for comp in components:
        if isinstance(comp, sp.Interval):
            records.append(
                {
                    "type": "interval",
                    "start": -math.inf if comp.start is -sp.oo else float(comp.start.evalf()),
                    "end": math.inf if comp.end is sp.oo else float(comp.end.evalf()),
                    "left_open": bool(comp.left_open),
                    "right_open": bool(comp.right_open),
                }
            )
        elif isinstance(comp, sp.FiniteSet):
            for pt in comp:
                val = float(pt.evalf())
                records.append(
                    {
                        "type": "point",
                        "start": val,
                        "end": val,
                        "left_open": False,
                        "right_open": False,
                    }
                )
    return records


@st.cache_data
def solve_inequality(ineq_str: str) -> dict[str, Any]:
    """Solve a univariate algebraic/rational inequality using SymPy."""
    cleaned = ineq_str.strip()
    if not cleaned:
        raise ValueError("Inequality string cannot be empty.")

    x_sym = sp.Symbol("x", real=True)
    local_dict = _build_local_dict(x_sym)

    # Support single and chained inequalities like "1 < 2x + 3 <= 7"
    rel_pattern = re.compile(r"(<=|>=|<|>)")
    tokens = rel_pattern.split(cleaned)
    op_map = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}

    if len(tokens) not in {3, 5}:
        raise ValueError("Provide a valid single or double-bounded inequality (e.g., 'x^2 - 4 >= 0').")

    parsed_parts = [
        parse_expr(tokens[i], local_dict=local_dict, transformations=_TRANSFORMS)
        for i in range(0, len(tokens), 2)
    ]
    ops = [tokens[i] for i in range(1, len(tokens), 2)]

    all_free = sorted(set().union(*(part.free_symbols for part in parsed_parts)), key=lambda s: s.name)
    if len(all_free) > 1:
        raise ValueError("solve_inequality supports univariate inequalities only.")
    var = all_free[0] if all_free else x_sym

    sol_set: sp.Set = sp.Reals
    latex_rels: list[str] = []
    for idx, op_str in enumerate(ops):
        l_expr, r_expr = parsed_parts[idx], parsed_parts[idx + 1]
        rel_obj = op_map[op_str](l_expr, r_expr, evaluate=False)
        latex_rels.append(sp.latex(rel_obj))
        ev = op_map[op_str](l_expr, r_expr)
        if ev is sp.true or ev is True:
            part_set: sp.Set = sp.Reals
        elif ev is sp.false or ev is False:
            part_set = sp.EmptySet
        else:
            part_set = sp.solve_univariate_inequality(rel_obj, var, relational=False)
        sol_set = sp.Intersection(sol_set, part_set)

    input_latex = r" \land ".join(latex_rels)

    interval_notation = _format_sympy_set(sol_set)
    try:
        relational_latex = sp.latex(sol_set.as_relational(var))
    except Exception:
        relational_latex = sp.latex(sol_set)

    return {
        "input_latex": input_latex,
        "interval_notation": interval_notation,
        "set_latex": sp.latex(sol_set),
        "relational_latex": relational_latex,
        "intervals": _extract_interval_records(sol_set),
        "is_empty": sol_set is sp.EmptySet,
        "is_all_reals": sol_set is sp.Reals,
    }
