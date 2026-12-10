"""Computational solver modules for the SIFI Calculator Streamlit app."""

from .linear_algebra import run_pca, solve_dc_power_grid, solve_eigen, solve_iterative_system
from .ode_solvers import (
    simulate_battery_cooling,
    simulate_resonance,
    solve_first_order_ode,
    solve_higher_order_ode,
)
from .root_finding import (
    solve_implied_vol,
    solve_inequality,
    solve_irr,
    solve_root,
)
from .scientific import (
    analyze_statistics,
    convert_base,
    solve_complex,
    solve_vectors,
)

__all__ = [
    "solve_eigen",
    "solve_iterative_system",
    "solve_dc_power_grid",
    "run_pca",
    "solve_root",
    "solve_irr",
    "solve_implied_vol",
    "solve_inequality",
    "solve_first_order_ode",
    "simulate_battery_cooling",
    "solve_higher_order_ode",
    "simulate_resonance",
    "solve_complex",
    "solve_vectors",
    "convert_base",
    "analyze_statistics",
]
