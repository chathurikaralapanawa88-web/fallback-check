"""Test the tool on public results from three real quantum computers.

data/real_devices.csv holds 252 device runs from qbench (CC BY 4.0). Sessions 1 to 3 are
the history and sessions 4 to 7 are the test. The method was developed on ibm_kingston only.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from fallback_check import assess_fallback, decide

COLUMNS = ("sim", "device", "shots", "qubits", "cx", "outcomes")
FILE = Path(__file__).parents[1] / "data" / "real_devices.csv"


def load():
    devices = defaultdict(list)
    with open(FILE, newline="") as f:
        for row in csv.DictReader(f):
            devices[row["machine"]].append({**row, **{c: int(row[c]) for c in COLUMNS}})
    return devices


def test_device(rows, threshold=0.60):
    """Return total, simulator wrong, accepted, accepted but wrong."""
    past = [r for r in rows if r["session"] <= "S03"]
    history = {c: np.array([r[c] for r in past]) for c in COLUMNS}
    counts = np.zeros(4, int)
    for r in (r for r in rows if r["session"] > "S03"):
        out = assess_fallback(r["sim"], r["shots"], r["qubits"], r["cx"], history, threshold, outcomes=r["outcomes"])
        wrong = out["decision"] != bool(decide(r["device"], r["shots"], threshold))
        ok = out["status"] == "PROVISIONAL"
        counts += [1, wrong, ok, ok and wrong]
    return counts


if __name__ == "__main__":
    for title, thresholds in (("threshold 0.60", [0.60]), ("thresholds 0.50 to 0.90", np.arange(50, 91, 5) / 100)):
        print(f"{title}\n{'machine':<15} runs  simulator wrong  PROVISIONAL  of these wrong")
        for name, rows in load().items():
            n, bad, ok, missed = sum(test_device(rows, t) for t in thresholds)
            print(f"{name:<15} {n:4}  {bad:15}  {ok:11}  {missed:14}")
