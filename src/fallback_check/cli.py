"""Command line tool. Results are printed as JSON."""
import argparse
import csv
import json
import sys

from .decisions import compare_pair, decide
from .policy import COLUMNS, assess_fallback


def read_history(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} has no column: {', '.join(missing)}")
        columns = [c for c in (*COLUMNS, "outcomes") if c in reader.fieldnames]
        rows = [{c: int(row[c]) for c in columns} for row in reader]
    history = {c: [row[c] for row in rows] for c in columns}
    if rows:
        decide(history["sim"], history["shots"])  # stops on impossible counts
        decide(history["device"], history["shots"])
    return history


def build_parser():
    p = argparse.ArgumentParser(prog="fallback-check", description="Check whether a simulator decision can stand in for a quantum device.")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("assess", help="judge a new simulator result")
    a.add_argument("--hits", type=int, required=True, help="shots that gave the event")
    a.add_argument("--shots", type=int, required=True)
    a.add_argument("--qubits", type=int, required=True, help="measured qubits")
    a.add_argument("--cx", type=int, required=True, help="two-qubit gates in the circuit the device runs")
    a.add_argument("--outcomes", type=int, default=1, help="bit strings that count as a hit (default 1)")
    a.add_argument("--history", help="CSV of past pairs with columns " + ", ".join(COLUMNS) + " and optionally outcomes")
    a.add_argument("--controls", help="CSV of other runs from the same day, with the same columns as the history")
    a.add_argument("--threshold", type=float, default=0.60)
    a.add_argument("--max-risk", type=float, default=0.05)
    c = sub.add_parser("compare", help="compare a simulator run with a device run")
    c.add_argument("--sim", type=json.loads, required=True, help='counts, for example \'{"00": 39, "11": 61}\'')
    c.add_argument("--device", type=json.loads, required=True)
    c.add_argument("--event", required=True, help="outcome to count, for example 11")
    c.add_argument("--threshold", type=float, default=0.60)
    t = sub.add_parser("train", help="check data, train, evaluate, choose a method and save a version")
    m = sub.add_parser("monitor", help="compare new runs with the saved version; exit code 2 means drift")
    for s in (t, m):
        s.add_argument("csv", help="runs with the columns machine, session, circuit, outcomes and those of a history")
        s.add_argument("--models", default="models", help="folder of saved versions")
    return p


def main(argv=None):
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        if a.command == "assess":
            history = read_history(a.history) if a.history else None
            controls = read_history(a.controls) if a.controls else None
            result = assess_fallback(a.hits, a.shots, a.qubits, a.cx, history, a.threshold, a.max_risk, a.outcomes, controls)
        elif a.command in ("train", "monitor"):
            from . import pipeline  # slow to load, so only when needed
            result = getattr(pipeline, a.command)(a.csv, a.models)
        else:
            result = compare_pair(a.sim, a.device, a.event, a.threshold)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    if a.command == "monitor" and result["drift"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
