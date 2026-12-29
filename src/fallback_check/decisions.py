"""Turn measurement counts into decisions."""
import numpy as np


def decide(count, shots, threshold=0.60):
    """True where count / shots is at or above the threshold."""
    count, shots = np.asarray(count), np.asarray(shots)
    if np.any(shots <= 0) or np.any(count < 0) or np.any(count > shots):
        raise ValueError("counts must be between 0 and shots, and shots above 0")
    # The small margin stops rounding from turning 60 of 100 into "below 0.60".
    return count >= threshold * shots - 1e-9


def compare_pair(sim_counts, qpu_counts, event, threshold=0.60):
    """Compare two count dictionaries, for example {"00": 39, "11": 61}."""
    out = {"event": event, "threshold": threshold}
    for name, counts in (("simulator", sim_counts), ("device", qpu_counts)):
        shots = sum(counts.values())
        hits = counts.get(event, 0)
        out[name] = {"shots": shots, "rate": hits / shots if shots else None,
                     "decision": bool(decide(hits, shots, threshold))}
    out["disagree"] = out["simulator"]["decision"] != out["device"]["decision"]
    return out
