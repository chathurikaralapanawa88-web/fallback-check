"""A small noisy simulator for the study circuits (1 to 3 qubits).

Circuit: RY on qubit 0, a chain of CX gates, then pairs of CX gates that cancel.
Without noise, P(all qubits read 1) = sin(theta / 2) ** 2.
"""
from functools import lru_cache
from itertools import product

import numpy as np

PAULI = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]


def _embed(ops, n):
    """Tensor product with qubit 0 as the leftmost bit."""
    full = np.eye(1)
    for q in range(n):
        full = np.kron(full, ops.get(q, np.eye(2)))
    return full


@lru_cache(maxsize=None)
def _paulis(qubits, n):
    return [_embed(dict(zip(qubits, p)), n) for p in product(PAULI, repeat=len(qubits))]


@lru_cache(maxsize=None)
def _cx(control, target, n):
    return _embed({control: np.diag([1, 0])}, n) + _embed({control: np.diag([0, 1]), target: PAULI[1]}, n)


def _depolarize(rho, qubits, n, strength):
    """Mix with the fully random state of the given qubits."""
    ops = _paulis(qubits, n)
    mixed = sum(p @ rho @ p.conj().T for p in ops) / len(ops)
    s = strength[:, None, None]
    return (1 - s) * rho + s * mixed


def two_qubit_gates(qubits, pairs):
    return np.where(np.asarray(qubits) > 1, np.asarray(qubits) - 1 + 2 * np.asarray(pairs), 0)


def _event_probability(theta, n, pairs, error):
    b = len(theta)
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    psi = np.zeros((b, 2 ** n))
    psi[:, 0], psi[:, 2 ** (n - 1)] = c, s
    rho = (psi[:, :, None] * psi[:, None, :]).astype(complex)
    rho = _depolarize(rho, (0,), n, error / 10)
    gates = [(q, q + 1) for q in range(n - 1)] + ([(0, 1)] * (2 * pairs) if n > 1 else [])
    for gate in gates:
        u = _cx(*gate, n)
        rho = _depolarize(u @ rho @ u.T, gate, n, error)
    prob = np.einsum("bii->bi", rho).real
    ones = np.array([bin(i).count("1") for i in range(2 ** n)])
    read = (1 - 1.3 * error)[:, None] ** ones * (0.7 * error)[:, None] ** (n - ones)
    return (prob * read).sum(1)


def event_probability(theta, qubits, pairs, error):
    """P(all qubits read 1) with noise. All inputs are arrays of the same length."""
    theta, qubits, pairs, error = map(np.asarray, (theta, qubits, pairs, error))
    out = np.empty(len(theta))
    for n, k in set(zip(qubits.tolist(), pairs.tolist())):
        pick = (qubits == n) & (pairs == k)
        out[pick] = _event_probability(theta[pick], n, k, error[pick].astype(float))
    return out


def make_pairs(rng, settings, error, threshold=0.60, drift=0.2, over_rotation=0.0):
    """Draw random circuits and give each one 4 simulator and device pairs.

    over_rotation (radians) turns the device too far. NoiseFormula cannot describe this error.
    """
    from .decisions import decide
    qubits = rng.integers(1, 4, settings)
    extra = np.where(qubits > 1, rng.integers(0, 6, settings), 0)
    ideal = rng.uniform(0.35, 0.85, settings)
    r = lambda x: np.repeat(x, 4)
    shots = np.tile([100, 100, 1000, 1000], settings)
    d = {"setting": r(np.arange(settings)), "qubits": r(qubits), "pairs": r(extra), "p_sim": r(ideal), "shots": shots}
    d["cx"] = two_qubit_gates(d["qubits"], d["pairs"])
    level = np.minimum(error * rng.lognormal(0, drift, len(shots)), 0.5)
    d["p_device"] = np.clip(event_probability(2 * np.arcsin(np.sqrt(d["p_sim"])) + over_rotation, d["qubits"], d["pairs"], level), 0, 1)
    d["sim"] = rng.binomial(shots, d["p_sim"])
    d["device"] = rng.binomial(shots, d["p_device"])
    d["disagree"] = decide(d["sim"], shots, threshold) != decide(d["device"], shots, threshold)
    return d
