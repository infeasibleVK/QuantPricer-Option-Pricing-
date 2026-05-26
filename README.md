<div align="center">

# ⚡ QuantPricer — Options Pricing Engine

### A Multi-Model European Options Pricing & Analytics Dashboard

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![SciPy](https://img.shields.io/badge/SciPy-Advanced_Math-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)](https://scipy.org)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive_Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com)

---

*A quantitative finance application that prices European Call & Put options using three industry-standard models, calculates risk sensitivities (Greeks), and solves for Implied Volatility — all powered by real-time market data and interactive visualizations.*

</div>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Pricing Models](#-pricing-models)
- [Project Architecture](#-project-architecture)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Mathematical Background](#-mathematical-background)
- [Screenshots](#-screenshots)
- [Tech Stack](#-tech-stack)
- [License](#-license)

---

## 🔎 Overview

**QuantPricer** is an interactive web-based dashboard for pricing European-style financial options. It implements three classical quantitative pricing models side-by-side, enabling direct comparison of their outputs and convergence behaviors. The application fetches **live market data** via Yahoo Finance, computes **historical volatility** from daily log returns, and provides a comprehensive analytics suite including the **five primary Greeks** and an **Implied Volatility solver**.

This project demonstrates core concepts in:
- **Stochastic Calculus** (Geometric Brownian Motion)
- **Numerical Methods** (Monte Carlo simulation, Binomial lattice, root-finding algorithms)
- **Risk Management** (Greeks / sensitivity analysis)
- **Financial Engineering** (option pricing theory, no-arbitrage pricing)

---

## ✨ Features

| Feature | Description |
|:--------|:------------|
| 🧮 **Three Pricing Models** | Black-Scholes-Merton (analytical), Monte Carlo (stochastic), Binomial Tree (lattice) |
| 📊 **Live Market Data** | Real-time stock prices and historical data via `yfinance` API |
| 📈 **Historical Volatility** | Annualized volatility calculated from 1-year daily log returns |
| 🔬 **The Greeks** | Delta (Δ), Gamma (Γ), Vega (ν), Theta (Θ), Rho (ρ) |
| 📐 **Implied Volatility** | Reverse-engineered from market prices using Brent's root-finding algorithm |
| 🎲 **Variance Reduction** | Antithetic Variates technique for faster Monte Carlo convergence |
| 🌳 **Memory-Optimized Tree** | O(N) space complexity using 1D array backward induction |
| 📉 **Convergence Analysis** | Visual proof that MC and Binomial Tree converge to the exact BSM price |
| 🎨 **Interactive Plotly Charts** | Zoomable, hoverable, exportable visualizations |
| 🌙 **Premium Dark Theme UI** | Glassmorphism-styled Streamlit dashboard |

---

## 📐 Pricing Models

### 1. Black-Scholes-Merton (BSM) — *Analytical Solution*

The BSM model provides an **exact closed-form solution** for European option prices under the assumptions of constant volatility, no dividends, and log-normally distributed stock prices.

```
d₁ = [ln(S/K) + (r + σ²/2) · T] / (σ · √T)
d₂ = d₁ - σ · √T

Call Price = S · N(d₁) - K · e^(-rT) · N(d₂)
Put Price  = K · e^(-rT) · N(-d₂) - S · N(-d₁)
```

Where `N(x)` is the cumulative standard normal distribution function.

### 2. Monte Carlo Simulation — *Stochastic Method*

Simulates thousands of possible future stock price paths using **Geometric Brownian Motion (GBM)**:

```
S_T = S₀ · exp[(r - σ²/2) · T + σ · √T · Z]     where Z ~ N(0, 1)
```

The option price is the **discounted expected payoff** across all simulated paths. This implementation includes **Antithetic Variates** — for every random draw `Z`, we also simulate with `-Z`, which halves the variance and doubles convergence speed.

### 3. Binomial Tree (CRR) — *Lattice Method*

Uses the **Cox-Ross-Rubinstein (CRR)** parameterization to build a discrete price tree:

```
u = e^(σ · √Δt)          (up factor)
d = 1 / u                (down factor)
p = (e^(r·Δt) - d) / (u - d)   (risk-neutral probability)
```

The tree is solved via **backward induction** — starting from all possible terminal payoffs and stepping backward to the present. This implementation uses a **memory-optimized 1D array** (O(N) space) instead of the naive 2D grid (O(N²) space).

---

## 🏗️ Project Architecture

```
option_pricing/
│
├── app.py                    # Streamlit dashboard (main entry point)
├── requirements.txt          # Python dependencies
├── README.md                 # This file
│
└── src/
    ├── __init__.py           # Package initializer
    ├── data.py               # Market data fetching & volatility computation
    ├── models.py             # Core pricing engines (BSM, MC, Binomial)
    └── analytics.py          # Greeks calculator & Implied Volatility solver
```

### Module Breakdown

| Module | Classes / Functions | Responsibility |
|:-------|:-------------------|:---------------|
| `data.py` | `fetch_stock_data()`, `get_current_price()`, `calculate_historical_volatility()`, `get_stock_info()` | Fetches live stock data from Yahoo Finance and computes annualized historical volatility using daily log returns. |
| `models.py` | `BlackScholesPricer`, `MonteCarloPricer`, `BinomialTreePricer` | Three OOP-based pricing engines with a consistent `.price()` interface and `.convergence_data()` for visualization. |
| `analytics.py` | `GreeksCalculator`, `implied_volatility()` | Calculates the five primary Greeks (Δ, Γ, ν, Θ, ρ) and solves for Implied Volatility using Brent's method. |
| `app.py` | Streamlit UI | Assembles all modules into an interactive dashboard with sidebar inputs, metric cards, and tabbed Plotly charts. |

---

## 🚀 Installation & Setup

### Prerequisites

- **Python 3.10+** installed on your system
- **pip** package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/quantpricer.git
cd quantpricer
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Dependencies:**
| Package | Version | Purpose |
|:--------|:--------|:--------|
| `streamlit` | ≥ 1.30.0 | Web dashboard framework |
| `yfinance` | ≥ 0.2.30 | Yahoo Finance API for live market data |
| `numpy` | ≥ 1.24.0 | Vectorized numerical computations |
| `scipy` | ≥ 1.11.0 | Statistical distributions & root-finding |
| `plotly` | ≥ 5.18.0 | Interactive chart visualizations |
| `pandas` | ≥ 2.0.0 | Data manipulation & analysis |

### Step 4: Run the Application

```bash
streamlit run app.py
```

The dashboard will open automatically at `http://localhost:8501`.

---

## 💡 Usage

1. **Enter a Stock Ticker** — Type any valid ticker symbol (e.g., `AAPL`, `MSFT`, `GOOGL`, `TSLA`) in the sidebar.
2. **Set Option Parameters** — Configure the Strike Price ($K$), Days to Expiration, and Risk-Free Rate.
3. **Adjust Simulation Settings** — Choose the number of Monte Carlo simulations (up to 500,000) and Binomial Tree steps (up to 5,000).
4. **Click "Calculate Prices"** — The engine fetches live data, runs all three models, and displays:
   - **Price comparison cards** with the deviation from the exact BSM solution
   - **The five Greeks** (Delta, Gamma, Vega, Theta, Rho)
   - **Implied Volatility** computed from a user-provided market price
5. **Explore the Charts** — Four interactive Plotly tabs:
   - 🔄 **Model Convergence** — Proves MC and Binomial converge to BSM
   - 📈 **Price vs Stock** — Option value curve across stock prices
   - 🎲 **Monte Carlo Paths** — Visualized GBM random walks
   - 📊 **Payoff Distribution** — Histogram of terminal payoffs

---

## 📘 Mathematical Background

### The Greeks

The Greeks are **partial derivatives** of the BSM formula that measure risk sensitivities:

| Greek | Symbol | Measures | Formula |
|:------|:------:|:---------|:--------|
| **Delta** | Δ | Price sensitivity to stock price | `N(d₁)` for calls, `N(d₁) - 1` for puts |
| **Gamma** | Γ | Rate of change of Delta | `N'(d₁) / (S · σ · √T)` |
| **Vega** | ν | Price sensitivity to volatility | `S · N'(d₁) · √T` |
| **Theta** | Θ | Time decay per day | `-(S·N'(d₁)·σ)/(2√T) - r·K·e^(-rT)·N(d₂)` |
| **Rho** | ρ | Price sensitivity to interest rate | `K·T·e^(-rT)·N(d₂)` |

### Implied Volatility (IV)

Implied Volatility is the **market's expectation** of future volatility. It is the value of σ that satisfies:

```
BSM_price(σ) = Market_Price
```

This is a **root-finding problem** solved using **Brent's method** (`scipy.optimize.brentq`), which is guaranteed to converge within the bracketing interval `[0.01, 5.0]`.

### Convergence Properties

| Model | Convergence Target | Condition |
|:------|:-------------------|:----------|
| Monte Carlo | → BSM Price | As N_simulations → ∞ |
| Binomial Tree | → BSM Price | As N_steps → ∞ |

Both numerical methods are benchmarked against the exact BSM solution to verify mathematical correctness.

---

## 📸 Screenshots

### The Main Dashboard & Pricing Engine
![Dashboard Landing Page](assets/dashboard_landing.png)

### Model Convergence Analysis
![Convergence Chart](assets/convergence_chart.png)

### Option Payoff & Monte Carlo Paths
![Monte Carlo Paths](assets/monte_carlo_paths.png)

---

## 🛠️ Tech Stack

| Layer | Technology | Role |
|:------|:-----------|:-----|
| **Frontend** | Streamlit | Interactive web dashboard |
| **Visualization** | Plotly | Interactive, zoomable charts |
| **Data** | yfinance + Pandas | Live market data pipeline |
| **Math Engine** | NumPy + SciPy | Vectorized computations, statistical distributions, root-finding |
| **Language** | Python 3.10+ | Core programming language |

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<div align="center">

**Built with 🧮 Mathematics and 🐍 Python**

*A Quantitative Finance Portfolio Project*

</div>
