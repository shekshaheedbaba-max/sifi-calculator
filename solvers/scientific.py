"""Scientific, algebraic, vector, base-N, and statistical solvers."""

from __future__ import annotations

import cmath
import math
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp
from scipy import stats


from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_COMPLEX_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _parse_complex_str(expr_str: str) -> complex:
    """Parse a complex number string supporting both 'i' and 'j' notation."""
    cleaned = expr_str.strip()
    if not cleaned:
        raise ValueError("Complex number input cannot be empty.")

    # Convert 'i' / 'j' imaginary units cleanly (e.g., 3+4i, -i, 2(1+i))
    sym_str = re.sub(r"(\d)([ij])(?![A-Za-z_0-9])", r"\1*I", cleaned)
    sym_str = re.sub(r"(?<![A-Za-z_0-9])[ij](?![A-Za-z_0-9])", "I", sym_str)

    try:
        expr = parse_expr(
            sym_str,
            local_dict={"e": sp.E, "pi": sp.pi, "I": sp.I},
            transformations=_COMPLEX_TRANSFORMS,
        )
        val = complex(expr.evalf())
    except Exception as exc:
        raise ValueError(f"Invalid complex number expression '{expr_str}': {exc}") from exc

    if not (math.isfinite(val.real) and math.isfinite(val.imag)):
        raise ValueError(f"Complex number '{expr_str}' evaluated to non-finite value.")
    return val


def _format_complex_rect(z: complex, digits: int = 6) -> str:
    """Format a complex number in clean a + bi notation."""
    re_val = 0.0 if abs(z.real) < 1e-12 else z.real
    im_val = 0.0 if abs(z.imag) < 1e-12 else z.imag
    if abs(im_val) < 1e-12:
        return f"{re_val:.{digits}g}"
    if abs(re_val) < 1e-12:
        return f"{im_val:.{digits}g}i"
    sign = "+" if im_val >= 0 else "-"
    return f"{re_val:.{digits}g} {sign} {abs(im_val):.{digits}g}i"


def _polar_details(z: complex) -> dict[str, float]:
    """Return modulus and argument (radians and degrees) for a complex number."""
    r, theta = cmath.polar(z)
    return {
        "modulus": float(r),
        "argument_rad": float(theta),
        "argument_deg": float(math.degrees(theta)),
    }


@st.cache_data
def solve_complex(z1_str: str, z2_str: str, operation: str) -> dict[str, Any]:
    """Perform complex arithmetic, polar conversions, and De Moivre powers/roots."""
    z1 = _parse_complex_str(z1_str)
    op = operation.strip().lower()
    polar_z1 = _polar_details(z1)

    z2: complex | None = None
    polar_z2: dict[str, float] | None = None
    if z2_str.strip():
        z2 = _parse_complex_str(z2_str)
        polar_z2 = _polar_details(z2)

    roots_list: list[dict[str, Any]] = []
    steps: list[str] = []
    result_z: complex | None = None

    if op in {"add", "+", "addition"}:
        if z2 is None:
            raise ValueError("z2 is required for addition.")
        result_z = z1 + z2
        steps.append(f"({ _format_complex_rect(z1) }) + ({ _format_complex_rect(z2) }) = { _format_complex_rect(result_z) }")
    elif op in {"subtract", "-", "subtraction"}:
        if z2 is None:
            raise ValueError("z2 is required for subtraction.")
        result_z = z1 - z2
        steps.append(f"({ _format_complex_rect(z1) }) - ({ _format_complex_rect(z2) }) = { _format_complex_rect(result_z) }")
    elif op in {"multiply", "*", "multiplication"}:
        if z2 is None:
            raise ValueError("z2 is required for multiplication.")
        result_z = z1 * z2
        steps.append(f"({ _format_complex_rect(z1) }) · ({ _format_complex_rect(z2) }) = { _format_complex_rect(result_z) }")
    elif op in {"divide", "/", "division"}:
        if z2 is None:
            raise ValueError("z2 is required for division.")
        if abs(z2) < 1e-15:
            raise ValueError("Cannot divide by zero complex number.")
        result_z = z1 / z2
        steps.append(f"({ _format_complex_rect(z1) }) / ({ _format_complex_rect(z2) }) = { _format_complex_rect(result_z) }")
    elif op in {"polar", "modulus", "argument"}:
        result_z = z1
        steps.append(
            f"Polar Form: r = {polar_z1['modulus']:.6g}, θ = {polar_z1['argument_rad']:.6g} rad "
            f"({polar_z1['argument_deg']:.4g}°)"
        )
    elif op in {"conjugate", "conj"}:
        result_z = z1.conjugate()
        steps.append(f"Conjugate of { _format_complex_rect(z1) } is { _format_complex_rect(result_z) }.")
    elif op in {"power", "pow", "de_moivre_power"}:
        if z2 is None or abs(z2.imag) > 1e-10:
            raise ValueError("Provide a real exponent in z2_str for De Moivre's power (e.g., '3').")
        n = z2.real
        r_pow = polar_z1["modulus"] ** n
        theta_pow = n * polar_z1["argument_rad"]
        result_z = cmath.rect(r_pow, theta_pow)
        steps.append(
            f"De Moivre's Theorem: z^{n:g} = ({polar_z1['modulus']:.4g})^{n:g} · "
            f"[cos({n:g}·{polar_z1['argument_rad']:.4g}) + i·sin({n:g}·{polar_z1['argument_rad']:.4g})]"
        )
    elif op in {"roots", "root", "de_moivre_roots"}:
        if z2 is None or abs(z2.imag) > 1e-10 or z2.real < 1 or abs(z2.real - round(z2.real)) > 1e-10:
            raise ValueError("Provide a positive integer n >= 1 in z2_str for n-th roots.")
        n = int(round(z2.real))
        r_root = polar_z1["modulus"] ** (1.0 / n)
        theta0 = polar_z1["argument_rad"]
        for k in range(n):
            angle_k = (theta0 + 2.0 * math.pi * k) / n
            zk = cmath.rect(r_root, angle_k)
            roots_list.append(
                {
                    "k": k,
                    "real": float(zk.real),
                    "imag": float(zk.imag),
                    "display": _format_complex_rect(zk),
                    "modulus": float(r_root),
                    "argument_rad": float(angle_k),
                    "argument_deg": float(math.degrees(angle_k)),
                }
            )
        result_z = cmath.rect(r_root, theta0 / n)
        steps.append(
            f"De Moivre {n}-th Roots: w_k = {r_root:.6g} · cis(({theta0:.4g} + 2πk) / {n}) for k = 0..{n - 1}"
        )
    else:
        raise ValueError(
            "Unsupported operation. Use one of: add, subtract, multiply, divide, "
            "polar, modulus, argument, conjugate, power, roots."
        )

    polar_res = _polar_details(result_z)
    return {
        "operation": op,
        "z1": {"real": float(z1.real), "imag": float(z1.imag), "display": _format_complex_rect(z1), **polar_z1},
        "z2": (
            {"real": float(z2.real), "imag": float(z2.imag), "display": _format_complex_rect(z2), **polar_z2}
            if z2 is not None and polar_z2 is not None
            else None
        ),
        "result": {
            "real": float(result_z.real),
            "imag": float(result_z.imag),
            "display": _format_complex_rect(result_z),
            **polar_res,
        },
        "roots": roots_list,
        "steps": steps,
    }


def _parse_vector_input(v: Sequence[float] | np.ndarray | str) -> np.ndarray:
    """Convert a sequence, NumPy array, or delimited string into a 1D float vector."""
    if isinstance(v, str):
        tokens = [tok for tok in re.split(r"[\s,;]+", v.strip().strip("[]()")) if tok]
        arr = np.asarray([float(tok) for tok in tokens], dtype=float)
    else:
        arr = np.asarray(v, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError("Vector cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector components must be finite numbers.")
    return arr.copy()


@st.cache_data
def solve_vectors(
    v1: Sequence[float] | np.ndarray | str,
    v2: Sequence[float] | np.ndarray | str,
) -> dict[str, Any]:
    """Compute dot product, cross product, magnitudes, angle, and projections."""
    u = _parse_vector_input(v1)
    w = _parse_vector_input(v2)
    if u.shape != w.shape:
        raise ValueError(f"Vectors must have matching dimensions (got {u.size} and {w.size}).")

    dim = int(u.size)
    dot_val = float(np.dot(u, w))
    mag_u = float(np.linalg.norm(u))
    mag_w = float(np.linalg.norm(w))

    unit_u = (u / mag_u).tolist() if mag_u > 1e-15 else None
    unit_w = (w / mag_w).tolist() if mag_w > 1e-15 else None

    if mag_u > 1e-15 and mag_w > 1e-15:
        cos_theta = max(-1.0, min(1.0, dot_val / (mag_u * mag_w)))
        angle_rad = float(math.acos(cos_theta))
        angle_deg = float(math.degrees(angle_rad))
        is_orthogonal = abs(dot_val) < 1e-10
        is_parallel = abs(abs(cos_theta) - 1.0) < 1e-10
    else:
        angle_rad = None
        angle_deg = None
        is_orthogonal = True
        is_parallel = False

    if dim == 3:
        cross_product: list[float] | None = np.cross(u, w).tolist()
    elif dim == 2:
        cross_product = [0.0, 0.0, float(u[0] * w[1] - u[1] * w[0])]
    else:
        cross_product = None

    scalar_proj_u_on_w = (dot_val / mag_w) if mag_w > 1e-15 else None
    vector_proj_u_on_w = ((dot_val / (mag_w * mag_w)) * w).tolist() if mag_w > 1e-15 else None

    scalar_proj_w_on_u = (dot_val / mag_u) if mag_u > 1e-15 else None
    vector_proj_w_on_u = ((dot_val / (mag_u * mag_u)) * u).tolist() if mag_u > 1e-15 else None

    return {
        "dimension": dim,
        "v1": u.tolist(),
        "v2": w.tolist(),
        "dot_product": dot_val,
        "cross_product": cross_product,
        "magnitude_v1": mag_u,
        "magnitude_v2": mag_w,
        "unit_v1": unit_u,
        "unit_v2": unit_w,
        "angle_rad": angle_rad,
        "angle_deg": angle_deg,
        "scalar_projection_v1_on_v2": scalar_proj_u_on_w,
        "vector_projection_v1_on_v2": vector_proj_u_on_w,
        "scalar_projection_v2_on_v1": scalar_proj_w_on_u,
        "vector_projection_v2_on_v1": vector_proj_w_on_u,
        "is_orthogonal": is_orthogonal,
        "is_parallel": is_parallel,
    }


@st.cache_data
def convert_base(value_str: str, from_base: int) -> dict[str, Any]:
    """Convert an integer across bases 2, 8, 10, and 16 with positional steps."""
    if from_base not in {2, 8, 10, 16}:
        raise ValueError("from_base must be 2, 8, 10, or 16.")

    raw = value_str.strip().upper()
    if not raw:
        raise ValueError("Input value cannot be empty.")

    sign = -1 if raw.startswith("-") else 1
    body = raw[1:] if raw[0] in "+-" else raw
    prefix_map = {2: "0B", 8: "0O", 16: "0X"}
    base_prefix = prefix_map.get(from_base)
    if base_prefix and body.startswith(base_prefix):
        body = body[len(base_prefix):]

    if not body:
        raise ValueError(f"Invalid base-{from_base} number: '{value_str}'.")

    valid_digits = "0123456789ABCDEF"[:from_base]
    if any(ch not in valid_digits for ch in body):
        raise ValueError(f"Invalid digit for base {from_base} in '{value_str}'.")

    dec_abs = int(body, from_base)
    dec_val = sign * dec_abs
    sign_prefix = "-" if sign < 0 and dec_abs != 0 else ""

    # Step-by-step positional expansion to base 10
    positional_terms: list[str] = []
    positional_rows: list[dict[str, Any]] = []
    length = len(body)
    for idx, ch in enumerate(body):
        power = length - 1 - idx
        digit_val = int(ch, from_base)
        term_val = digit_val * (from_base**power)
        positional_terms.append(f"{digit_val}×{from_base}^{power}")
        positional_rows.append(
            {
                "Digit": ch,
                "Digit Value": digit_val,
                "Position": power,
                "Weight": from_base**power,
                "Contribution": term_val,
            }
        )

    steps: list[str] = [
        f"**Positional Expansion (Base {from_base} → Base 10):** "
        f"{sign_prefix}({' + '.join(positional_terms)}) = {dec_val}"
    ]

    # Successive division steps for converting |dec_val| into target bases
    division_tables: dict[int, list[dict[str, Any]]] = {}
    hex_chars = "0123456789ABCDEF"
    for target_base in (2, 8, 16):
        if dec_abs == 0:
            division_tables[target_base] = [{"Quotient": 0, "Remainder": "0"}]
            continue
        q = dec_abs
        rows: list[dict[str, Any]] = []
        while q > 0:
            rem = q % target_base
            rows.append(
                {
                    "Dividend": q,
                    "Divisor": target_base,
                    "Quotient": q // target_base,
                    "Remainder": hex_chars[rem],
                }
            )
            q //= target_base
        division_tables[target_base] = rows

    bin_str = sign_prefix + bin(dec_abs)[2:]
    oct_str = sign_prefix + oct(dec_abs)[2:]
    dec_str = str(dec_val)
    hex_str = sign_prefix + hex(dec_abs)[2:].upper()

    steps.append(f"**Conversions:** BIN `{bin_str}` | OCT `{oct_str}` | DEC `{dec_str}` | HEX `{hex_str}`")

    return {
        "input": value_str.strip(),
        "from_base": from_base,
        "decimal_int": dec_val,
        "binary": bin_str,
        "octal": oct_str,
        "decimal": dec_str,
        "hexadecimal": hex_str,
        "positional_df": pd.DataFrame(positional_rows),
        "division_tables": division_tables,
        "steps": steps,
    }


@st.cache_data
def analyze_statistics(
    data_array: Sequence[float] | np.ndarray | pd.Series | str,
    lsl: float | None = None,
    usl: float | None = None,
) -> dict[str, Any]:
    """Compute descriptive stats, quartiles, skewness, IQR outliers, and Cp/Cpk capability."""
    if isinstance(data_array, str):
        tokens = [tok for tok in re.split(r"[\s,;]+", data_array.strip()) if tok]
        arr = np.asarray([float(tok) for tok in tokens], dtype=float)
    else:
        arr = np.asarray(data_array, dtype=float).reshape(-1)

    if arr.size == 0:
        raise ValueError("Data array cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Data array must contain only finite real numbers.")

    n = int(arr.size)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))

    # Multimodal frequency analysis
    unique_vals, counts = np.unique(arr, return_counts=True)
    max_freq = int(np.max(counts))
    modes = [float(v) for v, c in zip(unique_vals, counts) if c == max_freq] if max_freq > 1 else []

    var_sample = float(np.var(arr, ddof=1)) if n > 1 else 0.0
    var_pop = float(np.var(arr, ddof=0))
    std_sample = float(math.sqrt(var_sample))
    std_pop = float(math.sqrt(var_pop))

    q1, q2, q3 = [float(q) for q in np.percentile(arr, [25, 50, 75])]
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    outlier_mask = (arr < lower_fence) | (arr > upper_fence)
    outliers = [float(x) for x in arr[outlier_mask]]
    outlier_indices = [int(i) for i in np.where(outlier_mask)[0]]

    skewness = float(stats.skew(arr, bias=False)) if (n >= 3 and std_pop > 1e-15) else 0.0
    kurtosis = float(stats.kurtosis(arr, bias=False)) if (n >= 4 and std_pop > 1e-15) else 0.0

    # Statistical Process Control (SPC) & Cp / Cpk process capability
    ucl = mean_val + 3.0 * std_sample
    lcl = mean_val - 3.0 * std_sample
    cp: float | None = None
    cpk: float | None = None
    out_of_spec_count = 0
    defect_rate_pct = 0.0

    if lsl is not None and usl is not None and usl > lsl:
        if std_sample > 1e-15:
            cp = float((usl - lsl) / (6.0 * std_sample))
            cpk = float(min((usl - mean_val) / (3.0 * std_sample), (mean_val - lsl) / (3.0 * std_sample)))
        oos_mask = (arr < float(lsl)) | (arr > float(usl))
        out_of_spec_count = int(np.sum(oos_mask))
        defect_rate_pct = float((out_of_spec_count / n) * 100.0)

    summary_rows = [
        {"Metric": "Count (n)", "Value": float(n)},
        {"Metric": "Mean", "Value": mean_val},
        {"Metric": "Median", "Value": median_val},
        {"Metric": "Sample Variance (s²)", "Value": var_sample},
        {"Metric": "Sample Std Dev (s)", "Value": std_sample},
        {"Metric": "Population Variance (σ²)", "Value": var_pop},
        {"Metric": "Population Std Dev (σ)", "Value": std_pop},
        {"Metric": "Q1 (25%)", "Value": q1},
        {"Metric": "Q3 (75%)", "Value": q3},
        {"Metric": "IQR", "Value": iqr},
        {"Metric": "Skewness", "Value": skewness},
        {"Metric": "Excess Kurtosis", "Value": kurtosis},
    ]
    if cp is not None and cpk is not None:
        summary_rows.extend(
            [
                {"Metric": "Process Capability (Cp)", "Value": cp},
                {"Metric": "Centered Capability (Cpk)", "Value": cpk},
                {"Metric": "Out-of-Spec Defects (%)", "Value": defect_rate_pct},
            ]
        )
    summary_df = pd.DataFrame(summary_rows)

    return {
        "count": n,
        "mean": mean_val,
        "median": median_val,
        "modes": modes,
        "mode_frequency": max_freq if modes else 1,
        "variance_sample": var_sample,
        "variance_population": var_pop,
        "std_sample": std_sample,
        "std_population": std_pop,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "range": float(np.max(arr) - np.min(arr)),
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "outliers": outliers,
        "outlier_indices": outlier_indices,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "ucl": ucl,
        "lcl": lcl,
        "lsl": float(lsl) if lsl is not None else None,
        "usl": float(usl) if usl is not None else None,
        "cp": cp,
        "cpk": cpk,
        "out_of_spec_count": out_of_spec_count,
        "defect_rate_pct": defect_rate_pct,
        "summary_df": summary_df,
    }
