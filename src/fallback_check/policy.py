"""Decide what to do with a simulator result while the device is unavailable."""
import numpy as np

from .decisions import decide
from .rules import NoiseFormula

MIN_PAIRS = 24     # smallest history tested in the study
MAX_MISFIT = 3.0   # near 1 when the noise formula explains the history
COLUMNS = ("sim", "device", "shots", "qubits", "cx")


def assess_fallback(hits, shots, qubits, cx, history=None, threshold=0.60, max_risk=0.05):
    """Return PROVISIONAL, RECHECK or ABSTAIN, with the reason.

    history holds past simulator and device pairs from one device: a dictionary
    with the columns sim, device, shots, qubits and cx.
    """
    if not 0 < threshold < 1 or not 0 < max_risk < 1:
        raise ValueError("threshold and max_risk must be between 0 and 1")
    if qubits < 1 or cx < 0:
        raise ValueError("qubits must be at least 1 and cx at least 0")
    out = {"source": "simulator", "decision": bool(decide(hits, shots, threshold)),
           "rate": hits / shots, "threshold": threshold, "risk": None, "max_risk": max_risk,
           "status": "ABSTAIN", "reason": None, "history_pairs": 0}

    def abstain(reason):
        return {**out, "reason": reason}

    if history is None:
        return abstain("NO_HISTORY")
    history = {k: np.asarray(history[k]) for k in COLUMNS}
    out["history_pairs"] = len(history["sim"])
    if out["history_pairs"] < MIN_PAIRS:
        return abstain("TOO_FEW_PAIRS")
    for name, value in (("shots", shots), ("qubits", qubits), ("cx", cx)):
        if not history[name].min() <= value <= history[name].max():
            return abstain(f"OUTSIDE_HISTORY_{name.upper()}")
    formula = NoiseFormula(threshold).fit(history)
    if formula.misfit(history) > MAX_MISFIT:
        return abstain("FORMULA_DOES_NOT_FIT")
    new = {"sim": np.array([hits]), "shots": np.array([shots]), "qubits": np.array([qubits]), "cx": np.array([cx])}
    risk = float(formula.predict(new)[0])
    low = risk < max_risk
    return {**out, "risk": round(risk, 4), "status": "PROVISIONAL" if low else "RECHECK",
            "reason": "RISK_BELOW_LIMIT" if low else "RISK_AT_OR_ABOVE_LIMIT"}
