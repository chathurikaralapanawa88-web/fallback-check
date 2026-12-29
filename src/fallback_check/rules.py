"""Rules that need little or no training data."""
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

from .decisions import decide

MAX_SPREAD = 2.0  # real devices tested so far need 0.3 to 0.6


def scaled_distance_risk(sim, shots, threshold=0.60):
    """Higher means riskier. This orders pairs; it is not a probability."""
    sim, shots = np.asarray(sim), np.asarray(shots)
    return -np.abs(sim / shots - threshold) * np.sqrt(shots)


class NoiseFormula:
    """Fit loss per two-qubit gate and per qubit, then compute the risk.

    spread=True also estimates how much the noise level varies between runs.
    Real devices need this: their noise changes from day to day.
    """

    def __init__(self, threshold=0.60, spread=False):
        self.threshold, self.spread = threshold, spread

    def _loss(self, params, d):
        return params[0] * d["cx"] + params[1] * d["qubits"]

    def _floor(self, d):
        """Rate of the event when the output is fully random."""
        return d.get("outcomes", 1) / 2.0 ** d["qubits"]

    def _keep(self, params, d):
        return np.exp(-self._loss(params, d))

    def _device_rate(self, params, d):
        keep = self._keep(params, d)
        return keep * d["sim"] / d["shots"] + (1 - keep) * self._floor(d)

    def fit(self, d):
        rate = d["device"] / d["shots"]
        fun = lambda p: (self._device_rate(p, d) - rate) * np.sqrt(d["shots"])
        self.params_ = least_squares(fun, [0.01, 0.01], bounds=(0, 2)).x
        self.spread_ = self._fit_spread(d) if self.spread else 0.0
        return self

    def _fit_spread(self, d):
        """Relative spread of the noise level that explains the error left after shot noise."""
        mean, sd = self._shot_error(d)
        error2, change2 = (d["device"] / d["shots"] - mean) ** 2, self._change(d) ** 2
        extra = lambda c: np.sum(error2 / (sd ** 2 + c ** 2 * change2)) - (len(mean) - 2)
        if extra(0) <= 0:
            return 0.0
        return float(brentq(extra, 0, MAX_SPREAD)) if extra(MAX_SPREAD) < 0 else MAX_SPREAD

    def _change(self, d):
        """Change in the device rate for a relative change in the noise level."""
        return self._loss(self.params_, d) * self._keep(self.params_, d) * np.abs(d["sim"] / d["shots"] - self._floor(d))

    def _shot_error(self, d):
        """Expected device rate and its standard deviation from sampling alone."""
        n = d["shots"]
        s = (d["sim"] + 0.5) / (n + 1)
        mean = self._device_rate(self.params_, d)
        q = np.clip(mean, 1e-3, 1 - 1e-3)
        return mean, np.sqrt((self._keep(self.params_, d) ** 2 * s * (1 - s) + q * (1 - q)) / n)

    def _expected(self, d):
        """Expected device rate and its standard deviation."""
        mean, sd = self._shot_error(d)
        return mean, np.sqrt(sd ** 2 + (self.spread_ * self._change(d)) ** 2)

    def z_scores(self, d):
        """Distance of each device rate from its expected value, in standard deviations."""
        mean, sd = self._expected(d)
        return (d["device"] / d["shots"] - mean) / sd

    def misfit(self, d):
        """Mean squared error in units of the expected spread. Near 1 is a good fit."""
        return float(np.mean(self.z_scores(d) ** 2))

    def predict(self, d):
        """Probability that the device decision differs from the simulator decision."""
        n = d["shots"]
        mean, sd = self._expected(d)
        yes = norm.sf((self.threshold - 0.5 / n - mean) / sd)
        return np.where(decide(d["sim"], n, self.threshold), 1 - yes, yes)
