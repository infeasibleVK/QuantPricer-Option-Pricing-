"""
Options Pricing Dashboard - Streamlit Application

An interactive web dashboard for pricing European Call and Put options using
three quantitative methods: Black-Scholes-Merton, Monte Carlo Simulation,
and Binomial Trees. Also computes the Greeks and Implied Volatility.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data import get_current_price, calculate_historical_volatility, get_stock_info
from src.models import BlackScholesPricer, MonteCarloPricer, BinomialTreePricer
from src.analytics import GreeksCalculator, implied_volatility


# =============================================================================
# Page Configuration
# =============================================================================

st.set_page_config(
    page_title="Options Pricing Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# Custom CSS for Premium Look
# =============================================================================

st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global font */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #a8a8c8;
        font-size: 1rem;
        margin: 0.5rem 0 0 0;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.3);
    }
    .metric-label {
        color: #8b8bab;
        font-size: 0.78rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.4rem;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0;
    }
    .metric-value.green { color: #00d4aa; }
    .metric-value.blue { color: #6c8fff; }
    .metric-value.purple { color: #b06cff; }
    .metric-value.orange { color: #ff9f43; }
    .metric-value.red { color: #ff6b6b; }

    /* Price comparison table */
    .price-table {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .price-table h3 {
        color: #ffffff;
        font-size: 1.1rem;
        margin-bottom: 1rem;
    }

    /* Section headers */
    .section-header {
        color: #ffffff;
        font-size: 1.3rem;
        font-weight: 600;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(108, 143, 255, 0.3);
    }

    /* Greeks grid */
    .greek-card {
        background: linear-gradient(145deg, #1e1e3a, #252550);
        border: 1px solid rgba(108, 143, 255, 0.15);
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .greek-symbol {
        font-size: 1.5rem;
        font-weight: 700;
        color: #6c8fff;
    }
    .greek-name {
        font-size: 0.75rem;
        color: #8b8bab;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .greek-value {
        font-size: 1.2rem;
        font-weight: 600;
        color: #e0e0ff;
        margin-top: 0.3rem;
    }

    /* Hide Streamlit defaults */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a3e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown h2 {
        color: #ffffff;
    }
    section[data-testid="stSidebar"] label {
        color: #c0c0e0 !important;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Sidebar: User Inputs
# =============================================================================

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    # Stock Ticker
    ticker = st.text_input("📊 Stock Ticker", value="AAPL", help="e.g., AAPL, MSFT, GOOGL, TSLA")

    # Option Type
    option_type = st.selectbox("📋 Option Type", ["Call", "Put"])

    st.markdown("---")
    st.markdown("### 📐 Option Parameters")

    # Strike Price
    strike_price = st.number_input("Strike Price ($)", min_value=1.0, value=150.0, step=5.0,
                                    help="The price at which you can buy/sell the stock")

    # Days to Expiration
    days_to_exp = st.number_input("Days to Expiration", min_value=1, value=30, step=1,
                                   help="Number of calendar days until the option expires")

    # Risk-Free Rate
    risk_free_rate = st.number_input("Risk-Free Rate (%)", min_value=0.0, max_value=20.0,
                                      value=5.0, step=0.25,
                                      help="Annual risk-free interest rate (e.g., US Treasury rate)")

    # Market Price (for IV calculation)
    st.markdown("---")
    st.markdown("### 💰 Implied Volatility")
    market_price = st.number_input("Market Option Price ($)", min_value=0.01, value=5.0, step=0.5,
                                    help="The actual price of the option on the exchange (for IV calculation)")

    st.markdown("---")
    st.markdown("### 🔧 Simulation Settings")

    mc_simulations = st.select_slider("Monte Carlo Simulations",
                                       options=[1000, 5000, 10000, 50000, 100000, 500000],
                                       value=100000)

    bt_steps = st.select_slider("Binomial Tree Steps",
                                 options=[50, 100, 200, 500, 1000, 2000, 5000],
                                 value=1000)

    # Run button
    st.markdown("---")
    run_button = st.button("🚀 Calculate Prices", use_container_width=True, type="primary")


# =============================================================================
# Main Content
# =============================================================================

# Header
st.markdown("""
<div class="main-header">
    <h1>📈 Options Pricing Engine</h1>
    <p>European Option Pricing using Black-Scholes, Monte Carlo & Binomial Trees</p>
</div>
""", unsafe_allow_html=True)

if run_button:
    opt_type_lower = option_type.lower()
    T = days_to_exp / 365.0
    r = risk_free_rate / 100.0

    # ---- Fetch Market Data ----
    with st.spinner("📡 Fetching market data..."):
        try:
            stock_price = get_current_price(ticker)
            hist_vol = calculate_historical_volatility(ticker)
            stock_info = get_stock_info(ticker)
        except Exception as e:
            st.error(f"❌ Error fetching data for '{ticker}': {e}")
            st.stop()

    # ---- Display Stock Info ----
    st.markdown('<p class="section-header">📊 Market Data</p>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Current Price</p>
            <p class="metric-value green">${stock_price:.2f}</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Historical Volatility</p>
            <p class="metric-value blue">{hist_vol * 100:.2f}%</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Company</p>
            <p class="metric-value purple" style="font-size:1.1rem;">{stock_info['name']}</p>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Sector</p>
            <p class="metric-value orange" style="font-size:1.1rem;">{stock_info['sector']}</p>
        </div>""", unsafe_allow_html=True)

    # ---- Run Pricing Models ----
    st.markdown('<p class="section-header">💰 Option Prices</p>', unsafe_allow_html=True)

    with st.spinner("🧮 Running pricing models..."):
        # Black-Scholes
        bsm = BlackScholesPricer(stock_price, strike_price, T, r, hist_vol)
        bsm_price = bsm.price(opt_type_lower)

        # Monte Carlo
        mc = MonteCarloPricer(stock_price, strike_price, T, r, hist_vol,
                              num_simulations=mc_simulations)
        mc_price = mc.price(opt_type_lower)

        # Binomial Tree
        bt = BinomialTreePricer(stock_price, strike_price, T, r, hist_vol,
                                num_steps=bt_steps)
        bt_price = bt.price(opt_type_lower)

    # Price comparison cards
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Black-Scholes (Analytical)</p>
            <p class="metric-value green">${bsm_price:.4f}</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        mc_diff = abs(mc_price - bsm_price)
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Monte Carlo ({mc_simulations:,} sims)</p>
            <p class="metric-value blue">${mc_price:.4f}</p>
            <p style="color: #8b8bab; font-size: 0.75rem; margin-top: 0.3rem;">
                Δ from BSM: ${mc_diff:.4f}
            </p>
        </div>""", unsafe_allow_html=True)
    with col3:
        bt_diff = abs(bt_price - bsm_price)
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Binomial Tree ({bt_steps:,} steps)</p>
            <p class="metric-value purple">${bt_price:.4f}</p>
            <p style="color: #8b8bab; font-size: 0.75rem; margin-top: 0.3rem;">
                Δ from BSM: ${bt_diff:.4f}
            </p>
        </div>""", unsafe_allow_html=True)

    # ---- Greeks ----
    st.markdown('<p class="section-header">🔬 The Greeks</p>', unsafe_allow_html=True)

    greeks_calc = GreeksCalculator(stock_price, strike_price, T, r, hist_vol)
    greeks = greeks_calc.all_greeks(opt_type_lower)

    greek_symbols = {
        "Delta (Δ)": ("Δ", "Delta"),
        "Gamma (Γ)": ("Γ", "Gamma"),
        "Vega (ν)": ("ν", "Vega"),
        "Theta (Θ)": ("Θ", "Theta"),
        "Rho (ρ)": ("ρ", "Rho"),
    }

    cols = st.columns(5)
    for i, (key, value) in enumerate(greeks.items()):
        symbol, name = greek_symbols[key]
        with cols[i]:
            st.markdown(f"""
            <div class="greek-card">
                <p class="greek-symbol">{symbol}</p>
                <p class="greek-name">{name}</p>
                <p class="greek-value">{value:.6f}</p>
            </div>""", unsafe_allow_html=True)

    # ---- Implied Volatility ----
    st.markdown('<p class="section-header">📐 Implied Volatility</p>', unsafe_allow_html=True)

    iv = implied_volatility(market_price, stock_price, strike_price, T, r, opt_type_lower)

    col1, col2 = st.columns(2)
    with col1:
        if not np.isnan(iv):
            st.markdown(f"""
            <div class="metric-card">
                <p class="metric-label">Implied Volatility</p>
                <p class="metric-value orange">{iv * 100:.2f}%</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="metric-card">
                <p class="metric-label">Implied Volatility</p>
                <p class="metric-value red">N/A</p>
                <p style="color: #8b8bab; font-size: 0.75rem;">Could not converge. Check market price.</p>
            </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-label">Historical Volatility</p>
            <p class="metric-value blue">{hist_vol * 100:.2f}%</p>
            <p style="color: #8b8bab; font-size: 0.75rem; margin-top: 0.3rem;">
                {"IV > HV → Market expects more movement" if not np.isnan(iv) and iv > hist_vol else "IV ≤ HV → Market expects normal movement" if not np.isnan(iv) else ""}
            </p>
        </div>""", unsafe_allow_html=True)

    # ==================================================================
    # Interactive Plotly Charts
    # ==================================================================

    st.markdown('<p class="section-header">📊 Visualizations</p>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔄 Model Convergence",
        "📈 Option Price vs Stock Price",
        "🎲 Monte Carlo Paths",
        "📊 Payoff Distribution",
    ])

    # ---- Tab 1: Convergence Plot ----
    with tab1:
        st.markdown("#### Model Convergence to Black-Scholes Price")
        st.markdown("*As simulations/steps increase, both Monte Carlo and Binomial Tree converge to the exact BSM price.*")

        with st.spinner("Generating convergence data..."):
            mc_conv = mc.convergence_data(opt_type_lower, max_sims=mc_simulations)
            bt_conv = bt.convergence_data(opt_type_lower, max_steps=bt_steps)

        fig_conv = make_subplots(rows=1, cols=2,
                                  subplot_titles=("Monte Carlo Convergence", "Binomial Tree Convergence"),
                                  horizontal_spacing=0.1)

        # Monte Carlo convergence
        fig_conv.add_trace(
            go.Scatter(x=mc_conv["simulations"], y=mc_conv["prices"],
                       mode="lines", name="Monte Carlo",
                       line=dict(color="#6c8fff", width=2)),
            row=1, col=1
        )
        fig_conv.add_hline(y=bsm_price, line_dash="dash", line_color="#00d4aa",
                           annotation_text=f"BSM: ${bsm_price:.4f}",
                           annotation_position="top left", row=1, col=1)

        # Binomial Tree convergence
        fig_conv.add_trace(
            go.Scatter(x=bt_conv["steps"], y=bt_conv["prices"],
                       mode="lines", name="Binomial Tree",
                       line=dict(color="#b06cff", width=2)),
            row=1, col=2
        )
        fig_conv.add_hline(y=bsm_price, line_dash="dash", line_color="#00d4aa",
                           annotation_text=f"BSM: ${bsm_price:.4f}",
                           annotation_position="top left", row=1, col=2)

        fig_conv.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(26,26,46,0.8)",
            height=450,
            showlegend=False,
            font=dict(family="Inter", color="#e0e0ff"),
        )
        fig_conv.update_xaxes(title_text="Number of Simulations", row=1, col=1,
                               gridcolor="rgba(255,255,255,0.05)")
        fig_conv.update_xaxes(title_text="Number of Steps", row=1, col=2,
                               gridcolor="rgba(255,255,255,0.05)")
        fig_conv.update_yaxes(title_text="Option Price ($)", gridcolor="rgba(255,255,255,0.05)")

        st.plotly_chart(fig_conv, use_container_width=True)

    # ---- Tab 2: Option Price vs Stock Price ----
    with tab2:
        st.markdown("#### Option Price vs Underlying Stock Price")
        st.markdown("*How the option price changes as the stock price moves, calculated using BSM.*")

        stock_range = np.linspace(stock_price * 0.5, stock_price * 1.5, 200)
        call_prices_range = []
        put_prices_range = []

        for s in stock_range:
            bsm_temp = BlackScholesPricer(s, strike_price, T, r, hist_vol)
            call_prices_range.append(bsm_temp.call_price())
            put_prices_range.append(bsm_temp.put_price())

        fig_vs = go.Figure()

        fig_vs.add_trace(go.Scatter(
            x=stock_range, y=call_prices_range,
            mode="lines", name="Call Price",
            line=dict(color="#00d4aa", width=3),
        ))
        fig_vs.add_trace(go.Scatter(
            x=stock_range, y=put_prices_range,
            mode="lines", name="Put Price",
            line=dict(color="#ff6b6b", width=3),
        ))

        # Mark current stock price
        fig_vs.add_vline(x=stock_price, line_dash="dot", line_color="#ffcc00",
                          annotation_text=f"Current: ${stock_price:.2f}",
                          annotation_position="top")
        # Mark strike price
        fig_vs.add_vline(x=strike_price, line_dash="dash", line_color="#8b8bab",
                          annotation_text=f"Strike: ${strike_price:.2f}",
                          annotation_position="bottom")

        fig_vs.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(26,26,46,0.8)",
            height=500,
            xaxis_title="Stock Price ($)",
            yaxis_title="Option Price ($)",
            font=dict(family="Inter", color="#e0e0ff"),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
        )
        fig_vs.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
        fig_vs.update_yaxes(gridcolor="rgba(255,255,255,0.05)")

        st.plotly_chart(fig_vs, use_container_width=True)

    # ---- Tab 3: Monte Carlo Paths ----
    with tab3:
        st.markdown("#### Simulated Stock Price Paths (Monte Carlo)")
        st.markdown("*Each line represents one possible future trajectory of the stock price.*")

        with st.spinner("Simulating paths..."):
            num_display_paths = 100
            num_steps_display = max(int(days_to_exp), 30)
            paths = mc._simulate_paths(num_steps=num_steps_display)

        fig_paths = go.Figure()

        # Plot individual paths with transparency
        for i in range(min(num_display_paths, paths.shape[0])):
            fig_paths.add_trace(go.Scatter(
                x=list(range(paths.shape[1])),
                y=paths[i],
                mode="lines",
                line=dict(width=0.5, color=f"rgba(108,143,255,0.15)"),
                showlegend=False,
                hoverinfo="skip",
            ))

        # Add mean path
        mean_path = paths[:num_display_paths].mean(axis=0)
        fig_paths.add_trace(go.Scatter(
            x=list(range(paths.shape[1])),
            y=mean_path,
            mode="lines",
            name="Mean Path",
            line=dict(color="#ffcc00", width=3),
        ))

        # Add strike price line
        fig_paths.add_hline(y=strike_price, line_dash="dash", line_color="#ff6b6b",
                             annotation_text=f"Strike: ${strike_price:.2f}")

        fig_paths.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(26,26,46,0.8)",
            height=500,
            xaxis_title="Time Steps",
            yaxis_title="Stock Price ($)",
            font=dict(family="Inter", color="#e0e0ff"),
        )
        fig_paths.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
        fig_paths.update_yaxes(gridcolor="rgba(255,255,255,0.05)")

        st.plotly_chart(fig_paths, use_container_width=True)

    # ---- Tab 4: Payoff Distribution ----
    with tab4:
        st.markdown("#### Monte Carlo Payoff Distribution at Expiration")
        st.markdown("*Distribution of all simulated terminal payoffs. The mean of this distribution determines the option price.*")

        with st.spinner("Computing payoff distribution..."):
            np.random.seed(42)
            Z = np.random.standard_normal(mc_simulations)
            drift = (r - 0.5 * hist_vol ** 2) * T
            diffusion = hist_vol * np.sqrt(T)
            S_T = stock_price * np.exp(drift + diffusion * Z)

            if opt_type_lower == "call":
                payoffs = np.maximum(S_T - strike_price, 0)
            else:
                payoffs = np.maximum(strike_price - S_T, 0)

        # Filter non-zero payoffs for the histogram
        nonzero_payoffs = payoffs[payoffs > 0]

        fig_dist = go.Figure()

        fig_dist.add_trace(go.Histogram(
            x=nonzero_payoffs,
            nbinsx=80,
            marker=dict(
                color="rgba(108, 143, 255, 0.6)",
                line=dict(color="rgba(108, 143, 255, 1)", width=0.5),
            ),
            name="Payoff Distribution",
        ))

        # Mark the mean
        mean_payoff = np.mean(payoffs)
        discounted_mean = np.exp(-r * T) * mean_payoff
        fig_dist.add_vline(x=discounted_mean, line_dash="dash", line_color="#00d4aa",
                            annotation_text=f"Discounted Mean: ${discounted_mean:.4f}")

        pct_itm = (payoffs > 0).sum() / len(payoffs) * 100

        fig_dist.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(26,26,46,0.8)",
            height=500,
            xaxis_title="Payoff ($)",
            yaxis_title="Frequency",
            font=dict(family="Inter", color="#e0e0ff"),
            annotations=[
                dict(
                    x=0.98, y=0.95, xref="paper", yref="paper",
                    text=f"In-the-Money: {pct_itm:.1f}%",
                    showarrow=False, font=dict(size=14, color="#00d4aa"),
                    bgcolor="rgba(0,0,0,0.5)", bordercolor="#00d4aa",
                    borderwidth=1, borderpad=8,
                )
            ],
        )
        fig_dist.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
        fig_dist.update_yaxes(gridcolor="rgba(255,255,255,0.05)")

        st.plotly_chart(fig_dist, use_container_width=True)

    # ---- Summary Report ----
    st.markdown('<p class="section-header">📋 Summary Report</p>', unsafe_allow_html=True)

    report_data = {
        "Parameter": [
            "Stock Ticker", "Current Stock Price", "Strike Price",
            "Days to Expiration", "Time to Maturity (years)",
            "Risk-Free Rate", "Historical Volatility",
            "Option Type",
            "─── Prices ───",
            "Black-Scholes Price", "Monte Carlo Price", "Binomial Tree Price",
            "─── Greeks ───",
            "Delta (Δ)", "Gamma (Γ)", "Vega (ν)", "Theta (Θ)", "Rho (ρ)",
            "─── Volatility ───",
            "Historical Volatility",
            "Implied Volatility",
        ],
        "Value": [
            ticker.upper(), f"${stock_price:.2f}", f"${strike_price:.2f}",
            f"{days_to_exp} days", f"{T:.4f}",
            f"{risk_free_rate:.2f}%", f"{hist_vol * 100:.2f}%",
            option_type,
            "",
            f"${bsm_price:.4f}", f"${mc_price:.4f}", f"${bt_price:.4f}",
            "",
            f"{greeks['Delta (Δ)']:.6f}", f"{greeks['Gamma (Γ)']:.6f}",
            f"{greeks['Vega (ν)']:.6f}", f"{greeks['Theta (Θ)']:.6f}",
            f"{greeks['Rho (ρ)']:.6f}",
            "",
            f"{hist_vol * 100:.2f}%",
            f"{iv * 100:.2f}%" if not np.isnan(iv) else "N/A",
        ],
    }

    report_df = pd.DataFrame(report_data)
    st.dataframe(report_df, use_container_width=True, hide_index=True, height=600)

else:
    # Landing page when no calculation has been run yet
    st.markdown("""
    <div style="text-align: center; padding: 4rem 2rem;">
        <p style="font-size: 4rem; margin-bottom: 0;">🎯</p>
        <h2 style="color: #e0e0ff; font-size: 1.8rem; font-weight: 600;">
            Configure your option parameters
        </h2>
        <p style="color: #8b8bab; font-size: 1.1rem; max-width: 600px; margin: 1rem auto;">
            Use the sidebar to enter a stock ticker, strike price, and expiration date.
            Then click <strong style="color: #6c8fff;">Calculate Prices</strong> to run
            all three pricing models simultaneously.
        </p>
        <div style="display: flex; justify-content: center; gap: 2rem; margin-top: 2.5rem; flex-wrap: wrap;">
            <div style="background: linear-gradient(145deg, #1a1a2e, #16213e);
                        border: 1px solid rgba(0,212,170,0.2); border-radius: 12px;
                        padding: 1.5rem; width: 200px; text-align: center;">
                <p style="font-size: 2rem; margin: 0;">📐</p>
                <p style="color: #00d4aa; font-weight: 600; margin: 0.5rem 0 0.3rem 0;">Black-Scholes</p>
                <p style="color: #8b8bab; font-size: 0.8rem; margin: 0;">Exact analytical formula</p>
            </div>
            <div style="background: linear-gradient(145deg, #1a1a2e, #16213e);
                        border: 1px solid rgba(108,143,255,0.2); border-radius: 12px;
                        padding: 1.5rem; width: 200px; text-align: center;">
                <p style="font-size: 2rem; margin: 0;">🎲</p>
                <p style="color: #6c8fff; font-weight: 600; margin: 0.5rem 0 0.3rem 0;">Monte Carlo</p>
                <p style="color: #8b8bab; font-size: 0.8rem; margin: 0;">Stochastic simulation</p>
            </div>
            <div style="background: linear-gradient(145deg, #1a1a2e, #16213e);
                        border: 1px solid rgba(176,108,255,0.2); border-radius: 12px;
                        padding: 1.5rem; width: 200px; text-align: center;">
                <p style="font-size: 2rem; margin: 0;">🌳</p>
                <p style="color: #b06cff; font-weight: 600; margin: 0.5rem 0 0.3rem 0;">Binomial Tree</p>
                <p style="color: #8b8bab; font-size: 0.8rem; margin: 0;">Discrete lattice model</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
