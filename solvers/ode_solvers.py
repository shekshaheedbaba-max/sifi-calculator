"""Ordinary Differential Equation (ODE) solvers and engineering simulators.

Includes symbolic + RK4 1st-order ODE solving, EV Li-ion battery thermal
cooling simulation, symbolic + numerical 2nd/3rd-order linear ODEs with
resonance detection, and forced damped mechanical resonance simulation.
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp
from scipy.integrate import solve_ivp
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


def _ode_local_dict(t_sym: sp.Symbol, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create a safe SymPy parsing namespace for ODE expressions."""
    ns: dict[str, Any] = {
        "t": t_sym,
        "x": t_sym,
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
        "exp": sp.exp,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
    }
    if extra:
        ns.update(extra)
    return ns


def _normalize_indep_var(expr_str: str) -> str:
    """Normalize standalone 'x' to 't' and 'dy/dx' / 'dx' to 'dy/dt' / 'dt'."""
    out = re.sub(r"dy\s*/\s*dx", "dy/dt", expr_str)
    out = re.sub(r"(?<![A-Za-z_])dx(?![A-Za-z_0-9])", "dt", out)
    return re.sub(r"(?<![A-Za-z_])x(?![A-Za-z_0-9])", "t", out)


def _extract_differential_mn(ode_str: str) -> tuple[str, str] | None:
    """Detect differential form M*dx + N*dy = 0 (or M*dt + N*dy = 0)."""
    norm = _normalize_indep_var(ode_str.strip())
    if "dt" not in norm or "dy" not in norm or "dy/dt" in norm:
        return None
    if "=" in norm:
        lhs, rhs = norm.split("=", 1)
        combined = f"({lhs}) - ({rhs})"
    else:
        combined = norm

    # Use dummy symbols dt, dy to extract linear coefficients M and N
    t_sym = sp.Symbol("t", real=True)
    y_sym = sp.Symbol("y", real=True)
    dt_sym, dy_sym = sp.symbols("_dt_sym _dy_sym")
    replaced = re.sub(r"(?<![A-Za-z_])dt(?![A-Za-z_0-9])", "_dt_sym", combined)
    replaced = re.sub(r"(?<![A-Za-z_])dy(?![A-Za-z_0-9])", "_dy_sym", replaced)
    expr = parse_expr(
        replaced,
        local_dict=_ode_local_dict(t_sym, {"y": y_sym, "_dt_sym": dt_sym, "_dy_sym": dy_sym}),
        transformations=_TRANSFORMS,
    )
    m_expr = sp.simplify(expr.coeff(dt_sym))
    n_expr = sp.simplify(expr.coeff(dy_sym))
    if m_expr == 0 and n_expr == 0:
        return None
    return str(m_expr), str(n_expr)


def _rk4_integrate(
    rhs_fn: Any,
    t0: float,
    t1: float,
    y0: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, bool, str]:
    """Integrate y' = f(t, y) using 4th-order Runge-Kutta (RK4)."""
    t_vals: list[float] = [float(t0)]
    y_vals: list[float] = [float(y0)]
    t_curr = float(t0)
    y_curr = float(y0)
    max_steps = 200000

    for _ in range(max_steps):
        if t_curr >= t1 - 1e-12:
            break
        h = min(dt, t1 - t_curr)
        try:
            k1 = float(np.real(rhs_fn(t_curr, y_curr)))
            k2 = float(np.real(rhs_fn(t_curr + 0.5 * h, y_curr + 0.5 * h * k1)))
            k3 = float(np.real(rhs_fn(t_curr + 0.5 * h, y_curr + 0.5 * h * k2)))
            k4 = float(np.real(rhs_fn(t_curr + h, y_curr + h * k3)))
        except (ValueError, ZeroDivisionError, OverflowError, FloatingPointError) as exc:
            return (
                np.asarray(t_vals, dtype=float),
                np.asarray(y_vals, dtype=float),
                False,
                f"RK4 stopped at t = {t_curr:.4g} due to evaluation error: {exc}",
            )

        y_next = y_curr + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not math.isfinite(y_next) or abs(y_next) > 1e12:
            return (
                np.asarray(t_vals, dtype=float),
                np.asarray(y_vals, dtype=float),
                False,
                f"RK4 stopped at t = {t_curr:.4g}: numerical blow-up or singularity encountered.",
            )

        t_curr += h
        y_curr = y_next
        t_vals.append(t_curr)
        y_vals.append(y_curr)

    return (
        np.asarray(t_vals, dtype=float),
        np.asarray(y_vals, dtype=float),
        True,
        f"RK4 completed {len(t_vals) - 1} steps cleanly.",
    )


@st.cache_data
def solve_first_order_ode(
    ode_str: str,
    y0: float,
    t_span: tuple[float, float],
    dt: float = 0.05,
) -> dict[str, Any]:
    """Solve a 1st-order ODE symbolically (SymPy dsolve) and numerically (RK4).

    Supports standard explicit/implicit forms (e.g., ``dy/dt = -2*y + t``,
    ``y' + 2*y = exp(-t)``, or RHS ``-2*y + t``) as well as differential
    exact/non-exact forms ``M(x, y)*dx + N(x, y)*dy = 0``.
    """
    cleaned = ode_str.strip()
    if not cleaned:
        raise ValueError("ODE expression cannot be empty.")
    if len(t_span) != 2 or t_span[0] >= t_span[1]:
        raise ValueError("t_span must be a tuple (t0, t1) with t0 < t1.")
    if dt <= 0:
        raise ValueError("Time step dt must be strictly positive.")

    t0, t1 = float(t_span[0]), float(t_span[1])
    t_sym = sp.Symbol("t", real=True)
    y_func = sp.Function("y")
    y_sym = sp.Symbol("y", real=True)
    yp_sym = sp.Symbol("_yp_sym")

    steps: list[str] = []
    mn_pair = _extract_differential_mn(cleaned)

    if mn_pair is not None:
        m_str, n_str = mn_pair
        m_expr = parse_expr(m_str, local_dict=_ode_local_dict(t_sym, {"y": y_sym}), transformations=_TRANSFORMS)
        n_expr = parse_expr(n_str, local_dict=_ode_local_dict(t_sym, {"y": y_sym}), transformations=_TRANSFORMS)
        if n_expr == 0:
            raise ValueError("Coefficient N(t, y) of dy cannot be identically zero.")

        m_y = sp.simplify(sp.diff(m_expr, y_sym))
        n_t = sp.simplify(sp.diff(n_expr, t_sym))
        steps.append(
            f"**Differential Form:** $M(t, y)\\,dt + N(t, y)\\,dy = 0$ with "
            f"$M = {sp.latex(m_expr)}$, $N = {sp.latex(n_expr)}$."
        )
        steps.append(
            f"**Exactness Check:** $\\frac{{\\partial M}}{{\\partial y}} = {sp.latex(m_y)}$, "
            f"$\\frac{{\\partial N}}{{\\partial t}} = {sp.latex(n_t)}$."
        )
        if sp.simplify(m_y - n_t) == 0:
            steps.append("**Exact ODE Confirmed:** $\\partial M/\\partial y = \\partial N/\\partial t$. Integrating potential $\\psi(t, y) = C$.")
        else:
            mu_t_arg = sp.simplify((m_y - n_t) / n_expr)
            mu_y_arg = sp.simplify((n_t - m_y) / m_expr)
            if y_sym not in mu_t_arg.free_symbols:
                mu = sp.simplify(sp.exp(sp.integrate(mu_t_arg, t_sym)))
                steps.append(
                    f"**Non-Exact — Integrating Factor $\\mu(t)$:** "
                    f"$\\frac{{M_y - N_t}}{{N}} = {sp.latex(mu_t_arg)} \\implies "
                    f"\\mu(t) = \\exp\\left(\\int {sp.latex(mu_t_arg)}\\,dt\\right) = {sp.latex(mu)}$."
                )
            elif t_sym not in mu_y_arg.free_symbols:
                mu = sp.simplify(sp.exp(sp.integrate(mu_y_arg, y_sym)))
                steps.append(
                    f"**Non-Exact — Integrating Factor $\\mu(y)$:** "
                    f"$\\frac{{N_t - M_y}}{{M}} = {sp.latex(mu_y_arg)} \\implies "
                    f"\\mu(y) = \\exp\\left(\\int {sp.latex(mu_y_arg)}\\,dy\\right) = {sp.latex(mu)}$."
                )
            else:
                steps.append("**Non-Exact ODE:** Neither $\\mu(t)$ nor $\\mu(y)$ alone makes the equation exact; using general symbolic/RK4 solver.")

        rhs_expr = sp.simplify(-m_expr / n_expr)
        ode_eq = sp.Eq(y_func(t_sym).diff(t_sym), rhs_expr.subs(y_sym, y_func(t_sym)))
    else:
        norm_str = _normalize_indep_var(cleaned)
        has_deriv = any(tok in norm_str for tok in ("dy/dt", "y'(t)", "y'"))
        if has_deriv:
            expr_prep = (
                norm_str.replace("dy/dt", "_yp_sym")
                .replace("y'(t)", "_yp_sym")
                .replace("y'", "_yp_sym")
                .replace("y(t)", "y")
            )
            if "=" in expr_prep:
                lhs_s, rhs_s = expr_prep.split("=", 1)
                combined_s = f"({lhs_s}) - ({rhs_s})"
            else:
                combined_s = expr_prep
            parsed = parse_expr(
                combined_s,
                local_dict=_ode_local_dict(t_sym, {"y": y_sym, "_yp_sym": yp_sym}),
                transformations=_TRANSFORMS,
            )
            solved_rhs = sp.solve(parsed, yp_sym)
            if not solved_rhs:
                raise ValueError("Could not isolate dy/dt from the given ODE expression.")
            rhs_expr = sp.simplify(solved_rhs[0])
        else:
            rhs_expr = parse_expr(
                norm_str.replace("y(t)", "y"),
                local_dict=_ode_local_dict(t_sym, {"y": y_sym}),
                transformations=_TRANSFORMS,
            )
        ode_eq = sp.Eq(y_func(t_sym).diff(t_sym), rhs_expr.subs(y_sym, y_func(t_sym)))

        # Check linear form y' + P(t)y = Q(t) to provide integrating factor steps
        poly_check = sp.Poly(sp.expand(rhs_expr), y_sym) if rhs_expr.is_polynomial(y_sym) else None
        if poly_check is not None and poly_check.degree() <= 1:
            p_coeff = sp.simplify(-poly_check.coeff_monomial(y_sym))
            q_coeff = sp.simplify(poly_check.coeff_monomial(1))
            if p_coeff != 0:
                mu = sp.simplify(sp.exp(sp.integrate(p_coeff, t_sym)))
                steps.append(
                    f"**1st-Order Linear Form:** $y' + ({sp.latex(p_coeff)})y = {sp.latex(q_coeff)}$."
                )
                steps.append(
                    f"**Integrating Factor:** "
                    f"$\\mu(t) = \\exp\\left(\\int {sp.latex(p_coeff)}\\,dt\\right) = {sp.latex(mu)}$."
                )
            else:
                steps.append(f"**Direct Integration:** $y' = {sp.latex(q_coeff)}$.")

    # Classify ODE and attempt symbolic solution
    try:
        classification = list(sp.classify_ode(ode_eq, y_func(t_sym)))
    except Exception:
        classification = []

    if classification:
        steps.append(f"**SymPy Classification:** {', '.join(classification[:4])}.")

    analytical_latex = ""
    general_solution_latex = ""
    try:
        gen_sol = sp.dsolve(ode_eq, y_func(t_sym))
        if isinstance(gen_sol, list):
            gen_sol = gen_sol[0]
        general_solution_latex = sp.latex(gen_sol)
        try:
            ivp_sol = sp.dsolve(ode_eq, y_func(t_sym), ics={y_func(t0): sp.nsimplify(float(y0))})
            if isinstance(ivp_sol, list):
                ivp_sol = ivp_sol[0]
            analytical_latex = sp.latex(ivp_sol)
        except Exception:
            analytical_latex = general_solution_latex
    except Exception as exc:
        steps.append(f"**Symbolic Note:** Closed-form symbolic solution unavailable ({exc}); proceeding with RK4.")

    # Numerical RK4 integration
    rhs_fn = sp.lambdify((t_sym, y_sym), rhs_expr, modules=["numpy"])
    t_arr, y_arr, rk4_ok, rk4_msg = _rk4_integrate(rhs_fn, t0, t1, float(y0), float(dt))

    df = pd.DataFrame({"t": t_arr, "y(t)": y_arr})
    return {
        "t": t_arr.tolist(),
        "y": y_arr.tolist(),
        "df": df,
        "ode_latex": sp.latex(ode_eq),
        "analytical_latex": analytical_latex,
        "general_solution_latex": general_solution_latex,
        "classification": classification,
        "steps": steps,
        "rk4_converged": rk4_ok,
        "message": rk4_msg,
    }


@st.cache_data
def simulate_battery_cooling(
    T_init: float,
    T_ambient: float,
    k_cool: float,
    heat_gen_watts: float,
    thermal_mass: float,
    duration_min: float,
) -> dict[str, Any]:
    """Simulate EV Li-ion battery thermal dynamics with internal heat generation.

    Governing ODE (in seconds): dT/dt = -k_cool * (T - T_ambient) + P / C
    where P = heat_gen_watts (W), C = thermal_mass (J/K), and k_cool is in 1/s.
    """
    if thermal_mass <= 0:
        raise ValueError("thermal_mass must be strictly positive (J/K).")
    if k_cool < 0:
        raise ValueError("Cooling constant k_cool must be non-negative (1/s).")
    if heat_gen_watts < 0:
        raise ValueError("heat_gen_watts must be non-negative (W).")
    if duration_min <= 0:
        raise ValueError("duration_min must be strictly positive.")

    safe_threshold = 45.0
    q_rate = float(heat_gen_watts) / float(thermal_mass)  # K/s
    duration_sec = float(duration_min) * 60.0
    n_points = 300
    t_sec = np.linspace(0.0, duration_sec, n_points)
    t_min = t_sec / 60.0

    # RK4 integration for consistency with numerical workflow + exact steady-state calc
    def dT_dt(_t: float, temp: float) -> float:
        return -k_cool * (temp - T_ambient) + q_rate

    dt_step = duration_sec / 500.0
    t_rk, temp_rk, _, _ = _rk4_integrate(dT_dt, 0.0, duration_sec, float(T_init), dt_step)
    temps = np.interp(t_sec, t_rk, temp_rk)

    if k_cool > 1e-12:
        t_ss = float(T_ambient + q_rate / k_cool)
        analytical_latex = (
            rf"T(t) = {t_ss:.2f} + ({T_init:.2f} - {t_ss:.2f})\,e^{{-{k_cool:.5g}\,t}}"
        )
    else:
        t_ss = math.inf if q_rate > 0 else float(T_init)
        analytical_latex = rf"T(t) = {T_init:.2f} + {q_rate:.5g}\,t"

    peak_temp = float(np.max(temps))
    final_temp = float(temps[-1])

    # Determine time to reach safe threshold (< 45 °C)
    time_to_safe_min: float | None = None
    reaches_safe_within_duration = False
    if T_init < safe_threshold:
        time_to_safe_min = 0.0
        reaches_safe_within_duration = True
    elif k_cool > 1e-12 and t_ss < safe_threshold:
        ratio = (safe_threshold - t_ss) / (T_init - t_ss)
        if 0.0 < ratio <= 1.0:
            t_safe_sec = -math.log(ratio) / k_cool
            time_to_safe_min = t_safe_sec / 60.0
            reaches_safe_within_duration = time_to_safe_min <= duration_min

    if T_init < safe_threshold and peak_temp < safe_threshold:
        msg = f"Battery remains below {safe_threshold:.0f}°C throughout the simulation (Peak: {peak_temp:.2f}°C)."
    elif time_to_safe_min is not None:
        status = "within" if reaches_safe_within_duration else "beyond"
        msg = (
            f"Safe threshold (< {safe_threshold:.0f}°C) reached at {time_to_safe_min:.2f} min "
            f"({status} {duration_min:.1f} min window). Steady state: {t_ss:.2f}°C."
        )
    else:
        msg = (
            f"Cooling capacity insufficient to reach < {safe_threshold:.0f}°C; "
            f"steady-state temperature is {t_ss:.2f}°C."
        )

    df = pd.DataFrame({"Time (min)": t_min, "Temperature (°C)": temps})
    return {
        "time_min": t_min.tolist(),
        "temperature_c": temps.tolist(),
        "df": df,
        "peak_temp": peak_temp,
        "final_temp": final_temp,
        "steady_state_temp": t_ss,
        "time_to_safe_min": time_to_safe_min,
        "is_always_safe": bool(peak_temp < safe_threshold),
        "reaches_safe_within_duration": reaches_safe_within_duration,
        "analytical_latex": analytical_latex,
        "message": msg,
    }


@st.cache_data
def solve_higher_order_ode(
    order: int,
    coeffs: Sequence[float],
    forcing_str: str,
    ivp_conditions: Sequence[float],
    t_span: tuple[float, float],
) -> dict[str, Any]:
    """Solve 2nd or 3rd-order linear constant-coefficient ODEs symbolically & numerically."""
    if order not in {2, 3}:
        raise ValueError("order must be 2 or 3.")
    coeff_arr = [float(c) for c in coeffs]
    if len(coeff_arr) != order + 1:
        raise ValueError(f"Expected {order + 1} coefficients for order {order} ODE.")
    if abs(coeff_arr[0]) < 1e-14:
        raise ValueError("Leading coefficient cannot be zero.")
    if len(ivp_conditions) != order:
        raise ValueError(f"Expected {order} initial conditions [y(t0), y'(t0), ...].")
    if len(t_span) != 2 or t_span[0] >= t_span[1]:
        raise ValueError("t_span must be (t0, t1) with t0 < t1.")

    t0, t1 = float(t_span[0]), float(t_span[1])
    t_sym = sp.Symbol("t", real=True)
    r_sym = sp.Symbol("r")
    y_func = sp.Function("y")

    forcing_clean = _normalize_indep_var(forcing_str.strip() or "0")
    forcing_expr = parse_expr(forcing_clean, local_dict=_ode_local_dict(t_sym), transformations=_TRANSFORMS)
    if forcing_expr.free_symbols - {t_sym}:
        raise ValueError("Forcing function must depend only on t (or x).")

    # Characteristic equation & roots
    char_poly = sum(
        sp.nsimplify(coeff_arr[i]) * (r_sym ** (order - i)) for i in range(order + 1)
    )
    roots_dict = sp.roots(char_poly, r_sym)
    char_roots_num = [complex(r) for r in np.roots(coeff_arr)]

    if order == 2:
        a, b, c = coeff_arr
        disc = b * b - 4.0 * a * c
        if disc > 1e-10:
            root_classification = "Distinct Real Roots (Overdamped)"
        elif abs(disc) <= 1e-10:
            root_classification = "Repeated Real Roots (Critically Damped)"
        else:
            root_classification = "Complex Conjugate Roots (Underdamped)"
    else:
        has_complex = any(abs(r.imag) > 1e-8 for r in char_roots_num)
        root_classification = (
            "Real + Complex Conjugate Roots" if has_complex else "Real Characteristic Roots"
        )

    steps: list[str] = [
        f"**Characteristic Equation:** $${sp.latex(char_poly)} = 0$$",
        f"**Root Classification:** {root_classification}",
    ]

    # Build symbolic homogeneous & full ODE
    lhs_sym = sum(
        sp.nsimplify(coeff_arr[i]) * y_func(t_sym).diff(t_sym, order - i)
        for i in range(order + 1)
    )
    hom_eq = sp.Eq(lhs_sym, 0)
    full_eq = sp.Eq(lhs_sym, forcing_expr)

    complementary_latex = ""
    particular_latex = ""
    full_solution_latex = ""

    try:
        hom_sol = sp.dsolve(hom_eq, y_func(t_sym))
        complementary_latex = sp.latex(hom_sol.rhs)
        steps.append(f"**Complementary Function ($y_c$):** $$y_c(t) = {complementary_latex}$$")
    except Exception:
        pass

    ics_dict = {y_func(t0): sp.nsimplify(float(ivp_conditions[0]))}
    for k in range(1, order):
        ics_dict[y_func(t_sym).diff(t_sym, k).subs(t_sym, t0)] = sp.nsimplify(float(ivp_conditions[k]))

    try:
        gen_full = sp.dsolve(full_eq, y_func(t_sym))
        # Isolate particular terms not containing C1, C2, C3
        const_syms = {s for s in gen_full.rhs.free_symbols if re.match(r"^C\d+$", s.name)}
        yp_expr = sp.simplify(gen_full.rhs.subs({c_sym: 0 for c_sym in const_syms}))
        particular_latex = sp.latex(yp_expr)
        steps.append(f"**Particular Integral ($y_p$):** $$y_p(t) = {particular_latex}$$")

        ivp_sol = sp.dsolve(full_eq, y_func(t_sym), ics=ics_dict)
        full_solution_latex = sp.latex(ivp_sol)
    except Exception:
        full_solution_latex = f"y_c(t) = {complementary_latex}" if complementary_latex else ""

    # Resonance detection: secular t*exp(...) growth or forcing frequency matching imaginary root
    resonance_detected = False
    resonance_reasons: list[str] = []

    if forcing_expr != 0:
        for r_val in char_roots_num:
            if abs(r_val.real) < 1e-4 and abs(r_val.imag) > 1e-6:
                omega = abs(r_val.imag)
                # Check if forcing contains cos(omega*t) or sin(omega*t)
                if forcing_expr.has(sp.cos) or forcing_expr.has(sp.sin):
                    trig_args = [
                        atom.args[0]
                        for atom in forcing_expr.atoms(sp.cos, sp.sin)
                        if atom.args
                    ]
                    for arg in trig_args:
                        deriv_arg = sp.simplify(sp.diff(arg, t_sym))
                        if arg.has(t_sym) and not deriv_arg.free_symbols:
                            w_force = abs(float(sp.Abs(deriv_arg).evalf()))
                            if abs(w_force - omega) <= max(1e-3, 0.02 * omega):
                                resonance_detected = True
                                resonance_reasons.append(
                                    f"Undamped/near-undamped resonance: forcing frequency ω ≈ {w_force:.4g} "
                                    f"matches natural frequency ω_n ≈ {omega:.4g}."
                                )
            elif abs(r_val.imag) < 1e-6 and forcing_expr.has(sp.exp):
                exp_args = [atom.args[0] for atom in forcing_expr.atoms(sp.exp) if atom.args]
                for arg in exp_args:
                    deriv_arg = sp.simplify(sp.diff(arg, t_sym))
                    if arg.has(t_sym) and not deriv_arg.free_symbols:
                        k_exp = float(sp.re(deriv_arg).evalf())
                        if abs(k_exp - r_val.real) < 1e-4:
                            resonance_detected = True
                            resonance_reasons.append(
                                f"Exponential resonance: forcing mode e^({k_exp:.4g}t) matches characteristic root r = {r_val.real:.4g}."
                            )

    # Numerical solve via scipy.integrate.solve_ivp
    forcing_fn = sp.lambdify(t_sym, forcing_expr, modules=["numpy"])
    lead = coeff_arr[0]

    def system_ode(t_val: float, state: np.ndarray) -> list[float]:
        f_val = float(np.real(forcing_fn(t_val)))
        if order == 2:
            y_val, dy_val = state
            d2y_val = (f_val - coeff_arr[1] * dy_val - coeff_arr[2] * y_val) / lead
            return [dy_val, d2y_val]
        y_val, dy_val, d2y_val = state
        d3y_val = (f_val - coeff_arr[1] * d2y_val - coeff_arr[2] * dy_val - coeff_arr[3] * y_val) / lead
        return [dy_val, d2y_val, d3y_val]

    t_eval = np.linspace(t0, t1, 300)
    sol = solve_ivp(
        system_ode,
        (t0, t1),
        [float(v) for v in ivp_conditions],
        t_eval=t_eval,
        method="RK45",
        rtol=1e-7,
        atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(f"Numerical ODE integration failed: {sol.message}")

    df_dict: dict[str, Any] = {
        "t": sol.t,
        "y(t)": sol.y[0],
        "y'(t)": sol.y[1],
    }
    if order == 3:
        df_dict["y''(t)"] = sol.y[2]
    df = pd.DataFrame(df_dict)

    return {
        "order": order,
        "t": sol.t.tolist(),
        "y": sol.y[0].tolist(),
        "dy": sol.y[1].tolist(),
        "d2y": sol.y[2].tolist() if order == 3 else None,
        "df": df,
        "characteristic_roots": [{"real": float(r.real), "imag": float(r.imag)} for r in char_roots_num],
        "characteristic_roots_sympy": [sp.latex(r) for r in roots_dict.keys()],
        "root_classification": root_classification,
        "complementary_latex": complementary_latex,
        "particular_latex": particular_latex,
        "full_solution_latex": full_solution_latex,
        "resonance_detected": resonance_detected,
        "resonance_reason": " ".join(resonance_reasons) if resonance_reasons else "No resonance condition detected.",
        "steps": steps,
        "message": f"Solved {order}-order linear ODE cleanly over [{t0}, {t1}].",
    }


@st.cache_data
def simulate_resonance(
    mass: float,
    damping_c: float,
    stiffness_k: float,
    force_amp: float,
    freq_range: tuple[float, float],
) -> dict[str, Any]:
    """Simulate forced damped harmonic oscillation and frequency response.

    Models: m * x'' + c * x' + k * x = F0 * cos(omega * t).
    """
    if mass <= 0 or stiffness_k <= 0:
        raise ValueError("mass and stiffness_k must be strictly positive.")
    if damping_c < 0 or force_amp < 0:
        raise ValueError("damping_c and force_amp must be non-negative.")
    if len(freq_range) != 2 or freq_range[0] < 0 or freq_range[0] >= freq_range[1]:
        raise ValueError("freq_range must be (w_min, w_max) with 0 <= w_min < w_max.")

    m = float(mass)
    c = float(damping_c)
    k = float(stiffness_k)
    f0 = float(force_amp)

    omega_n = math.sqrt(k / m)
    freq_n_hz = omega_n / (2.0 * math.pi)
    zeta = c / (2.0 * math.sqrt(m * k))
    omega_d = omega_n * math.sqrt(max(0.0, 1.0 - zeta * zeta)) if zeta < 1.0 else 0.0

    if zeta == 0.0:
        regime = "Undamped"
    elif zeta < 1.0 - 1e-6:
        regime = "Underdamped"
    elif abs(zeta - 1.0) <= 1e-6:
        regime = "Critically Damped"
    else:
        regime = "Overdamped"

    w_min, w_max = float(freq_range[0]), float(freq_range[1])
    omegas = np.linspace(w_min, w_max, 300)
    denom = np.sqrt((k - m * omegas**2) ** 2 + (c * omegas) ** 2)
    safe_denom = np.where(denom < 1e-12, 1e-12, denom)
    amplitudes = f0 / safe_denom
    phases = np.arctan2(c * omegas, k - m * omegas**2)

    if zeta < 1.0 / math.sqrt(2.0):
        resonant_freq = omega_n * math.sqrt(max(0.0, 1.0 - 2.0 * zeta * zeta))
    else:
        resonant_freq = 0.0

    if c == 0.0 and resonant_freq > 0.0:
        peak_amplitude = float("inf")
    else:
        peak_denom = math.sqrt((k - m * resonant_freq**2) ** 2 + (c * resonant_freq) ** 2)
        peak_amplitude = float(f0 / peak_denom) if peak_denom > 1e-12 else float("inf")

    # Simulate displacement over time at resonant/natural driving frequency if in range, else midpoint
    if w_min <= omega_n <= w_max:
        w_drive = omega_n
    else:
        w_drive = 0.5 * (w_min + w_max)

    t_end = max(10.0, 8.0 * (2.0 * math.pi / max(omega_n, 0.1)))
    t_eval = np.linspace(0.0, t_end, 400)

    def mech_ode(t_val: float, state: np.ndarray) -> list[float]:
        disp, vel = state
        acc = (f0 * math.cos(w_drive * t_val) - c * vel - k * disp) / m
        return [vel, acc]

    sol = solve_ivp(mech_ode, (0.0, t_end), [0.0, 0.0], t_eval=t_eval, method="RK45", rtol=1e-7, atol=1e-9)

    freq_response_df = pd.DataFrame(
        {
            "Frequency (rad/s)": omegas,
            "Amplitude": amplitudes,
            "Phase (rad)": phases,
        }
    )
    time_response_df = pd.DataFrame(
        {
            "Time (s)": sol.t,
            "Displacement (m)": sol.y[0],
            "Velocity (m/s)": sol.y[1],
        }
    )

    return {
        "natural_freq_rad": omega_n,
        "natural_freq_hz": freq_n_hz,
        "damping_ratio": zeta,
        "damped_freq_rad": omega_d,
        "damping_regime": regime,
        "resonant_freq_rad": resonant_freq,
        "peak_amplitude": peak_amplitude,
        "driving_freq_used": w_drive,
        "freq_response_df": freq_response_df,
        "time_response_df": time_response_df,
        "message": (
            f"ω_n = {omega_n:.4f} rad/s ({freq_n_hz:.4f} Hz), "
            f"ζ = {zeta:.4f} ({regime})."
        ),
    }
