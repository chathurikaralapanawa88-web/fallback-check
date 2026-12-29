"""Decide what to do with a simulator result while the device is unavailable."""
import numpy as np

from .decisions import decide
from .rules import NoiseFormula

MIN_PAIRS = 24     # smallest history tested in the study
MAX_MISFIT = 3.0   # near 1 when the noise formula explains the history
MAX_DROP = 2.0     # a control this many standard deviations too low is a warning
COLUMNS = ("sim", "device", "shots", "qubits", "cx")


def assess_fallback(hits, shots, qubits, cx, history=None, threshold=0.60, max_risk=0.05, outcomes=1,
                    controls=None):
    """Return PROVISIONAL, RECHECK or ABSTAIN, with the reason.

    history holds past simulator and device pairs from one device: a dictionary
    with the columns sim, device, shots, qubits and cx. Use the number of measured
    qubits and the two-qubit gates in the circuit the device really ran.
    outcomes is how many bit strings count as a hit; history may hold it as a column.
    controls holds other runs from the same day, with the same columns as history.
    """
    if not 0 < threshold < 1 or not 0 < max_risk < 1:
        raise ValueError("threshold and max_risk must be between 0 and 1")
    if qubits < 1 or cx < 0 or not 1 <= outcomes < 2 ** qubits:
        raise ValueError("qubits must be at least 1, cx at least 0 and outcomes from 1 to 2**qubits - 1")
    out = {"source": "simulator", "decision": bool(decide(hits, shots, threshold)),
           "rate": hits / shots, "threshold": threshold, "risk": None, "max_risk": max_risk,
           "status": "ABSTAIN", "reason": None, "history_pairs": 0}

    def abstain(reason):
        return {**out, "reason": reason}

    if history is None:
        return abstain("NO_HISTORY")
    history = {k: np.asarray(history[k]) for k in (*COLUMNS, "outcomes") if k in history}
    out["history_pairs"] = len(history["sim"])
    if out["history_pairs"] < MIN_PAIRS:
        return abstain("TOO_FEW_PAIRS")
    for name, value in (("shots", shots), ("qubits", qubits), ("cx", cx)):
        if not history[name].min() <= value <= history[name].max():
            return abstain(f"OUTSIDE_HISTORY_{name.upper()}")
    formula = NoiseFormula(threshold, spread=True).fit(history)
    if formula.misfit(history) > MAX_MISFIT:
        return abstain("FORMULA_DOES_NOT_FIT")
    if controls is not None:
        controls = {k: np.asarray(controls[k]) for k in (*COLUMNS, "outcomes") if k in controls}
        if len(controls["sim"]) == 0:
            raise ValueError("controls has no rows")
        if formula.z_scores(controls).min() <= -MAX_DROP:
            return abstain("CONTROLS_FAILED")
    new = {"sim": np.array([hits]), "shots": np.array([shots]), "qubits": np.array([qubits]), "cx": np.array([cx]),
           "outcomes": np.array([outcomes])}
    # Rare device failures happen, so a short history cannot support a risk near zero.
    risk = max(float(formula.predict(new)[0]), 1 / (out["history_pairs"] + 2))
    low = risk < max_risk
    return {**out, "risk": round(risk, 4), "status": "PROVISIONAL" if low else "RECHECK",
            "reason": "RISK_BELOW_LIMIT" if low else "RISK_AT_OR_ABOVE_LIMIT"}
