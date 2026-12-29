"""Rules that need little or no training data."""
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from .decisions import decide


def scaled_distance_risk(sim, shots, threshold=0.60):
    """Higher means riskier. This orders pairs; it is not a probability."""
    sim, shots = np.asarray(sim), np.asarray(shots)
    return -np.abs(sim / shots - threshold) * np.sqrt(shots)


class NoiseFormula:
    """Fit loss per two-qubit gate and per qubit, then compute the risk."""

    def __init__(self, threshold=0.60):
        self.threshold = threshold

    def _keep(self, params, d):
        return np.exp(-(params[0] * d["cx"] + params[1] * d["qubits"]))

    def _device_rate(self, params, d):
        keep = self._keep(params, d)
        return keep * d["sim"] / d["shots"] + (1 - keep) / 2.0 ** d["qubits"]

    def fit(self, d):
        rate = d["device"] / d["shots"]
        fun = lambda p: (self._device_rate(p, d) - rate) * np.sqrt(d["shots"])
        self.params_ = least_squares(fun, [0.01, 0.01], bounds=(0, 2)).x
        return self

    def _expected(self, d):
        """Expected device rate and its standard deviation."""
        n = d["shots"]
        s = (d["sim"] + 0.5) / (n + 1)
        mean = self._device_rate(self.params_, d)
        q = np.clip(mean, 1e-3, 1 - 1e-3)
        return mean, np.sqrt((self._keep(self.params_, d) ** 2 * s * (1 - s) + q * (1 - q)) / n)

    def misfit(self, d):
        """Mean squared error in units of the expected spread. Near 1 is a good fit."""
        mean, sd = self._expected(d)
        return float(np.mean(((d["device"] / d["shots"] - mean) / sd) ** 2))

    def predict(self, d):
        """Probability that the device decision differs from the simulator decision."""
        n = d["shots"]
        mean, sd = self._expected(d)
        yes = norm.sf((self.threshold - 0.5 / n - mean) / sd)
        return np.where(decide(d["sim"], n, self.threshold), 1 - yes, yes)
