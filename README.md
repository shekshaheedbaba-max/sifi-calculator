# ⚡ SIFI Calculator — Applied Math & Engineering Suite

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20App%20URL%20Placeholder-FF4B4B?style=flat-square&logo=streamlit)](https://your-streamlit-app-url.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python)](https://www.python.org/)
[![SymPy](https://img.shields.io/badge/SymPy-CAS-3B5526?style=flat-square)](https://www.sympy.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?style=flat-square)](https://plotly.com/)

**SIFI Calculator** (`shekshaheedbaba-max/sifi-calculator`) is an interactive Streamlit computational mathematics, quantitative finance, and engineering simulation suite powered by **SymPy**, **NumPy**, **SciPy**, **Pandas**, and **Plotly**.

---

## 🎯 Dual Workspace Modes

Switch effortlessly in the sidebar between two tailored workflows, with **1-click `Load Sample`** presets across every module:

### 1. Academic Math Mode
Designed for students, educators, and theoretical verification:
- **Linear Systems & Eigen**: Exact symbolic eigenvalues, eigenvectors, and characteristic polynomials (up to $3 \times 3$ via SymPy, numerical QR/Schur for larger matrices), Jacobi & Gauss-Seidel iterative convergence tables with spectral radius $\rho(T)$ checks, and PCA covariance eigendecomposition.
- **Root Finding & Inequalities**: Symbolic differentiation with Newton-Raphson & Bisection convergence tables, plus exact interval solutions for univariate inequalities via SymPy.
- **Differential Equations**: 1st-order ODEs (exact, non-exact integrating factors, linear, separable) with SymPy `dsolve` + custom RK4 stepping, and 2nd/3rd-order linear ODEs with complementary/particular decomposition and interactive $y$ vs $y'$ phase portraits.
- **Scientific & Stats Suite**: Complex arithmetic & De Moivre powers/roots on the Argand plane, 2D/3D vector algebra & projections, Base-2/8/10/16 positional conversions, and descriptive statistics.

### 2. Real-World Industry Mode
Designed for applied engineering and quantitative finance scenarios:
- **DC Power Grid Load Flow**: Solves multi-bus nodal conductance/susceptance networks via Gauss-Seidel/Jacobi with convergence diagnostics.
- **EV Li-Ion Battery Thermal Cooling**: Live simulation of $\frac{dT}{dt} = -k(T - T_{\text{amb}}) + \frac{P}{C}$ with pack sliders and safe thermal threshold ($< 45^\circ\text{C}$) monitoring.
- **Project IRR (₹) & Black-Scholes Implied Volatility**: Solves $\text{NPV}(r) = 0$ with interactive NPV profile curves and computes European option implied volatility $\sigma$ & Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta$).
- **Structural / Suspension Resonance**: Live sliders for mass $m$, damping $c$, and stiffness $k$ tracking natural frequency $\omega_n$, damping ratio $\zeta$, amplitude-frequency peak shifts, and displacement over time.
- **Multivariate PCA & Outlier Profiling**: CSV upload for dimensionality reduction (scree plot + 2D PC scatter) and Tukey IQR outlier flagging.

---

## 📁 Project Structure

```text
sifi-calculator/
├── .streamlit/
│   └── config.toml
├── solvers/
│   ├── __init__.py
│   ├── linear_algebra.py
│   ├── root_finding.py
│   ├── ode_solvers.py
│   └── scientific.py
├── app.py
├── requirements.txt
└── README.md
```

---

## 🚀 Local Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/shekshaheedbaba-max/sifi-calculator.git
   cd sifi-calculator
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Run the Streamlit application**
   ```bash
   python -m streamlit run app.py
   ```
