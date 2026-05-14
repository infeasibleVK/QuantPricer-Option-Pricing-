"""
Data Layer: Fetches real-time stock data and computes historical volatility.
Uses yfinance to pull market data from Yahoo Finance.
"""

import yfinance as yf
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def fetch_stock_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """
    Fetch historical stock data from Yahoo Finance.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'MSFT').
        period: Lookback period for historical data (default: '1y').

    Returns:
        DataFrame with OHLCV data indexed by date.
    """
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period)

    if hist.empty:
        raise ValueError(f"No data found for ticker '{ticker}'. Please check the symbol.")

    return hist


def get_current_price(ticker: str) -> float:
    """
    Get the most recent closing price for a given stock ticker.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        Current stock price as a float.
    """
    hist = fetch_stock_data(ticker, period="5d")
    return float(hist["Close"].iloc[-1])


def calculate_historical_volatility(ticker: str, period: str = "1y") -> float:
    """
    Calculate the annualized historical volatility of a stock based on daily log returns.

    The formula:
        daily_returns = ln(S_t / S_{t-1})
        sigma_daily = std(daily_returns)
        sigma_annual = sigma_daily * sqrt(252)

    where 252 is the number of trading days in a year.

    Args:
        ticker: Stock ticker symbol.
        period: Lookback period (default: '1y').

    Returns:
        Annualized historical volatility as a float (e.g., 0.25 for 25%).
    """
    hist = fetch_stock_data(ticker, period=period)
    close_prices = hist["Close"]

    # Calculate daily log returns
    log_returns = np.log(close_prices / close_prices.shift(1)).dropna()

    # Annualize the standard deviation of daily returns
    daily_vol = log_returns.std()
    annual_vol = daily_vol * np.sqrt(252)

    return float(annual_vol)


def get_stock_info(ticker: str) -> dict:
    """
    Get basic stock information (name, sector, currency).

    Args:
        ticker: Stock ticker symbol.

    Returns:
        Dictionary with stock metadata.
    """
    stock = yf.Ticker(ticker)
    info = stock.info

    return {
        "name": info.get("shortName", ticker),
        "sector": info.get("sector", "N/A"),
        "currency": info.get("currency", "USD"),
        "market_cap": info.get("marketCap", "N/A"),
    }
