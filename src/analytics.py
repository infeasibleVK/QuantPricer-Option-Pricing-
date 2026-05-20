"""
Analytics Layer: Greeks calculations and Implied Volatility solver.

The Greeks measure the sensitivity of an option's price to changes in
underlying market parameters. They are derived from the Black-Scholes model.

Implied Volatility is the volatility value that, when plugged into the BSM
formula, produces a price matching the observed market price of the option.
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


# =============================================================================
# Greeks Calculator
# =============================================================================

class GreeksCalculator:
    """
    Calculates the five primary Greeks for European options using BSM formulas.

    Greeks:
        Delta (Δ): Sensitivity of option price to a $1 change in stock price.
        Gamma (Γ): Rate of change of Delta per $1 change in stock price.
        Vega  (ν): Sensitivity of option price to a 1% change in volatility.
        Theta (Θ): Sensitivity of option price to passage of one day.
        Rho   (ρ): Sensitivity of option price to a 1% change in interest rate.
    """

    def __init__(self, S: float, K: float, T: float, r: float, sigma: float):
        """
        Args:
            S: Current stock price.
            K: Strike price.
            T: Time to expiration in years.
            r: Risk-free interest rate (annualized).
            sigma: Volatility (annualized).
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma

    def _d1(self) -> float:
        return (np.log(self.S / self.K) + (self.r + 0.5 * self.sigma ** 2) * self.T) / \
               (self.sigma * np.sqrt(self.T))

    def _d2(self) -> float:
        return self._d1() - self.sigma * np.sqrt(self.T)

    def delta(self, option_type: str = "call") -> float:
        """
        Delta: How much the option price changes for a $1 move in the stock.
        Call Delta is between 0 and 1. Put Delta is between -1 and 0.
        """
        d1 = self._d1()
        if option_type.lower() == "call":
            return float(norm.cdf(d1))
        else:
            return float(norm.cdf(d1) - 1)

    def gamma(self) -> float:
        """
        Gamma: How fast Delta changes. Same for both calls and puts.
        A high Gamma means the option is very sensitive to stock price moves.
        """
        d1 = self._d1()
        return float(norm.pdf(d1) / (self.S * self.sigma * np.sqrt(self.T)))

    def vega(self) -> float:
        """
        Vega: How much the option price changes for a 1% change in volatility.
        Same for both calls and puts.
        Returned per 1% change (i.e., divided by 100).
        """
        d1 = self._d1()
        return float(self.S * norm.pdf(d1) * np.sqrt(self.T) / 100)

    def theta(self, option_type: str = "call") -> float:
        """
        Theta: How much the option price decays per day due to time passing.
        Returned as a daily value (divided by 365).
        """
        d1 = self._d1()
        d2 = self._d2()

        # Common term
        term1 = -(self.S * norm.pdf(d1) * self.sigma) / (2 * np.sqrt(self.T))

        if option_type.lower() == "call":
            term2 = -self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(d2)
            return float((term1 + term2) / 365)
        else:
            term2 = self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(-d2)
            return float((term1 + term2) / 365)

    def rho(self, option_type: str = "call") -> float:
        """
        Rho: How much the option price changes for a 1% change in interest rate.
        Returned per 1% change (i.e., divided by 100).
        """
        d2 = self._d2()
        if option_type.lower() == "call":
            return float(self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(d2) / 100)
        else:
            return float(-self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(-d2) / 100)

    def all_greeks(self, option_type: str = "call") -> dict:
        """
        Calculate all five Greeks at once.

        Returns:
            Dictionary with Delta, Gamma, Vega, Theta, and Rho values.
        """
        return {
            "Delta (Δ)": self.delta(option_type),
            "Gamma (Γ)": self.gamma(),
            "Vega (ν)": self.vega(),
            "Theta (Θ)": self.theta(option_type),
            "Rho (ρ)": self.rho(option_type),
        }


# =============================================================================
# Implied Volatility Solver
# =============================================================================

def _bsm_price(S: float, K: float, T: float, r: float, sigma: float,
               option_type: str = "call") -> float:
    """Helper: Calculate BSM price for a given sigma (used internally by the IV solver)."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type.lower() == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def implied_volatility(market_price: float, S: float, K: float, T: float,
                        r: float, option_type: str = "call") -> float:
    """
    Calculate the Implied Volatility using Brent's root-finding method.

    This function finds the volatility (sigma) such that:
        BSM_price(sigma) - market_price = 0

    Brent's method is used because it is robust and guaranteed to converge
    as long as the root lies within the bracketing interval [a, b].

    Args:
        market_price: The observed market price of the option.
        S: Current stock price.
        K: Strike price.
        T: Time to expiration in years.
        r: Risk-free interest rate.
        option_type: 'call' or 'put'.

    Returns:
        Implied volatility as a float (e.g., 0.30 for 30%).

    Raises:
        ValueError: If the IV cannot be found within the search range [0.01, 5.0].
    """
    # Define the objective function: BSM_price(sigma) - market_price = 0
    def objective(sigma):
        return _bsm_price(S, K, T, r, sigma, option_type) - market_price

    try:
        # Search for sigma in the range [1%, 500%]
        iv = brentq(objective, 0.01, 5.0, xtol=1e-6, maxiter=200)
        return float(iv)
    except ValueError:
        # If root not found in range, return NaN
        return float("nan")
