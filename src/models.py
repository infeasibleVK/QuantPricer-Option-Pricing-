"""
Pricing Engine: Three quantitative models for European option pricing.

Models implemented:
    1. Black-Scholes-Merton (BSM) - Analytical closed-form solution
    2. Monte Carlo Simulation - Stochastic GBM-based simulation
    3. Binomial Tree - Discrete lattice model with backward induction

All models price European Call and Put options only.
"""

import numpy as np
from scipy.stats import norm


# =============================================================================
# 1. Black-Scholes-Merton Model
# =============================================================================

class BlackScholesPricer:
    """
    Analytical Black-Scholes-Merton pricer for European options.

    The BSM formula provides an exact closed-form solution under the assumptions
    of constant volatility, no dividends, and log-normal stock price distribution.

    Formulas:
        d1 = [ln(S/K) + (r + sigma^2/2) * T] / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)

        Call Price = S * N(d1) - K * e^(-rT) * N(d2)
        Put Price  = K * e^(-rT) * N(-d2) - S * N(-d1)

    where N(x) is the cumulative standard normal distribution function.
    """

    def __init__(self, S: float, K: float, T: float, r: float, sigma: float):
        """
        Args:
            S: Current stock price.
            K: Strike price of the option.
            T: Time to expiration in years (e.g., 30 days = 30/365).
            r: Risk-free interest rate (annualized, e.g., 0.05 for 5%).
            sigma: Volatility of the underlying stock (annualized, e.g., 0.25 for 25%).
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma

    def _d1(self) -> float:
        """Calculate d1 component of BSM formula."""
        return (np.log(self.S / self.K) + (self.r + 0.5 * self.sigma ** 2) * self.T) / \
               (self.sigma * np.sqrt(self.T))

    def _d2(self) -> float:
        """Calculate d2 component of BSM formula."""
        return self._d1() - self.sigma * np.sqrt(self.T)

    def call_price(self) -> float:
        """Calculate the European call option price."""
        d1 = self._d1()
        d2 = self._d2()
        return self.S * norm.cdf(d1) - self.K * np.exp(-self.r * self.T) * norm.cdf(d2)

    def put_price(self) -> float:
        """Calculate the European put option price."""
        d1 = self._d1()
        d2 = self._d2()
        return self.K * np.exp(-self.r * self.T) * norm.cdf(-d2) - self.S * norm.cdf(-d1)

    def price(self, option_type: str = "call") -> float:
        """
        Calculate the option price.

        Args:
            option_type: 'call' or 'put'.

        Returns:
            The calculated option price.
        """
        if option_type.lower() == "call":
            return self.call_price()
        elif option_type.lower() == "put":
            return self.put_price()
        else:
            raise ValueError("option_type must be 'call' or 'put'.")


# =============================================================================
# 2. Monte Carlo Simulation
# =============================================================================

class MonteCarloPricer:
    """
    Monte Carlo pricer for European options using Geometric Brownian Motion (GBM).

    The stock price is simulated as:
        S_T = S_0 * exp[(r - sigma^2/2) * T + sigma * sqrt(T) * Z]

    where Z ~ N(0, 1) is a standard normal random variable.

    Antithetic Variates:
        For each random draw Z, we also use -Z. This variance reduction
        technique ensures that the simulation converges faster to the true
        price with fewer simulations.

    The option price is the discounted expected payoff:
        C = e^(-rT) * E[max(S_T - K, 0)]   (for calls)
        P = e^(-rT) * E[max(K - S_T, 0)]   (for puts)
    """

    def __init__(self, S: float, K: float, T: float, r: float, sigma: float,
                 num_simulations: int = 100_000, use_antithetic: bool = True):
        """
        Args:
            S: Current stock price.
            K: Strike price.
            T: Time to expiration in years.
            r: Risk-free interest rate (annualized).
            sigma: Volatility (annualized).
            num_simulations: Number of Monte Carlo paths to simulate.
            use_antithetic: Whether to use Antithetic Variates for variance reduction.
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.num_simulations = num_simulations
        self.use_antithetic = use_antithetic

    def _simulate_terminal_prices(self) -> np.ndarray:
        """
        Simulate terminal stock prices using GBM.

        Returns:
            Array of simulated stock prices at expiration.
        """
        np.random.seed(42)  # Reproducibility
        Z = np.random.standard_normal(self.num_simulations)

        # GBM formula for terminal price
        drift = (self.r - 0.5 * self.sigma ** 2) * self.T
        diffusion = self.sigma * np.sqrt(self.T)

        S_T = self.S * np.exp(drift + diffusion * Z)

        if self.use_antithetic:
            # Use -Z for antithetic paths
            S_T_anti = self.S * np.exp(drift + diffusion * (-Z))
            S_T = np.concatenate([S_T, S_T_anti])

        return S_T

    def _simulate_paths(self, num_steps: int = 252) -> np.ndarray:
        """
        Simulate full stock price paths (for visualization).

        Args:
            num_steps: Number of time steps in each path.

        Returns:
            2D array of shape (num_paths, num_steps+1) with stock price paths.
        """
        np.random.seed(42)
        num_paths = min(self.num_simulations, 200)  # Limit paths for visualization
        dt = self.T / num_steps

        paths = np.zeros((num_paths, num_steps + 1))
        paths[:, 0] = self.S

        for t in range(1, num_steps + 1):
            Z = np.random.standard_normal(num_paths)
            paths[:, t] = paths[:, t - 1] * np.exp(
                (self.r - 0.5 * self.sigma ** 2) * dt + self.sigma * np.sqrt(dt) * Z
            )

        return paths

    def call_price(self) -> float:
        """Calculate European call price via Monte Carlo."""
        S_T = self._simulate_terminal_prices()
        payoffs = np.maximum(S_T - self.K, 0)
        return float(np.exp(-self.r * self.T) * np.mean(payoffs))

    def put_price(self) -> float:
        """Calculate European put price via Monte Carlo."""
        S_T = self._simulate_terminal_prices()
        payoffs = np.maximum(self.K - S_T, 0)
        return float(np.exp(-self.r * self.T) * np.mean(payoffs))

    def price(self, option_type: str = "call") -> float:
        """Calculate the option price."""
        if option_type.lower() == "call":
            return self.call_price()
        elif option_type.lower() == "put":
            return self.put_price()
        else:
            raise ValueError("option_type must be 'call' or 'put'.")

    def convergence_data(self, option_type: str = "call", max_sims: int = None) -> dict:
        """
        Generate convergence data showing how the Monte Carlo price
        stabilises as the number of simulations increases.

        Returns:
            Dictionary with 'simulations' and 'prices' arrays.
        """
        if max_sims is None:
            max_sims = self.num_simulations

        np.random.seed(42)
        Z = np.random.standard_normal(max_sims)

        drift = (self.r - 0.5 * self.sigma ** 2) * self.T
        diffusion = self.sigma * np.sqrt(self.T)
        S_T = self.S * np.exp(drift + diffusion * Z)

        if option_type.lower() == "call":
            payoffs = np.maximum(S_T - self.K, 0)
        else:
            payoffs = np.maximum(self.K - S_T, 0)

        # Calculate running average at logarithmically spaced intervals
        checkpoints = np.unique(np.logspace(1, np.log10(max_sims), num=200).astype(int))
        prices = []
        for n in checkpoints:
            avg_payoff = np.mean(payoffs[:n])
            prices.append(np.exp(-self.r * self.T) * avg_payoff)

        return {
            "simulations": checkpoints.tolist(),
            "prices": prices,
        }


# =============================================================================
# 3. Binomial Tree Model
# =============================================================================

class BinomialTreePricer:
    """
    Binomial Tree pricer for European options using the CRR (Cox-Ross-Rubinstein) model.

    The CRR model parameters:
        u = e^(sigma * sqrt(dt))     (up factor)
        d = 1 / u                    (down factor)
        p = (e^(r*dt) - d) / (u - d) (risk-neutral probability)

    Memory Optimization:
        Instead of storing the entire 2D tree (O(N^2) memory), we use a single
        1D array that is overwritten at each backward step (O(N) memory).
        This is critical for large N (e.g., N=10,000 steps).

    Steps:
        1. Forward pass: Calculate all possible terminal stock prices at expiration.
        2. Calculate payoffs at the terminal nodes.
        3. Backward induction: Step backward through the tree, calculating the
           discounted expected value at each node.
    """

    def __init__(self, S: float, K: float, T: float, r: float, sigma: float,
                 num_steps: int = 1000):
        """
        Args:
            S: Current stock price.
            K: Strike price.
            T: Time to expiration in years.
            r: Risk-free interest rate (annualized).
            sigma: Volatility (annualized).
            num_steps: Number of time steps in the binomial tree.
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.num_steps = num_steps

    def _build_and_price(self, option_type: str = "call") -> float:
        """
        Build the binomial tree and price the option using backward induction.
        Uses memory-optimized 1D array approach.

        Args:
            option_type: 'call' or 'put'.

        Returns:
            The calculated European option price.
        """
        dt = self.T / self.num_steps
        u = np.exp(self.sigma * np.sqrt(dt))  # Up factor
        d = 1.0 / u                            # Down factor
        p = (np.exp(self.r * dt) - d) / (u - d)  # Risk-neutral probability
        discount = np.exp(-self.r * dt)

        # Step 1: Calculate terminal stock prices (all N+1 possible end states)
        # At the final step, the stock price at node j is: S * u^j * d^(N-j)
        stock_prices = self.S * u ** np.arange(self.num_steps, -1, -1) * \
                       d ** np.arange(0, self.num_steps + 1)

        # Step 2: Calculate payoffs at terminal nodes
        if option_type.lower() == "call":
            option_values = np.maximum(stock_prices - self.K, 0)
        else:
            option_values = np.maximum(self.K - stock_prices, 0)

        # Step 3: Backward induction (memory-optimized, overwrites the 1D array)
        for step in range(self.num_steps - 1, -1, -1):
            option_values = discount * (p * option_values[:-1] + (1 - p) * option_values[1:])

        return float(option_values[0])

    def call_price(self) -> float:
        """Calculate European call price via Binomial Tree."""
        return self._build_and_price("call")

    def put_price(self) -> float:
        """Calculate European put price via Binomial Tree."""
        return self._build_and_price("put")

    def price(self, option_type: str = "call") -> float:
        """Calculate the option price."""
        if option_type.lower() == "call":
            return self.call_price()
        elif option_type.lower() == "put":
            return self.put_price()
        else:
            raise ValueError("option_type must be 'call' or 'put'.")

    def convergence_data(self, option_type: str = "call", max_steps: int = None) -> dict:
        """
        Generate convergence data showing how the Binomial Tree price
        converges toward the BSM price as the number of steps increases.

        Returns:
            Dictionary with 'steps' and 'prices' arrays.
        """
        if max_steps is None:
            max_steps = self.num_steps

        step_values = list(range(10, min(max_steps, 500) + 1, 5))
        prices = []

        for n in step_values:
            pricer = BinomialTreePricer(self.S, self.K, self.T, self.r, self.sigma, num_steps=n)
            prices.append(pricer.price(option_type))

        return {
            "steps": step_values,
            "prices": prices,
        }
