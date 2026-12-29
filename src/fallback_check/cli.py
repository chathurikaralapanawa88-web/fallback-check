"""Command line tool. Results are printed as JSON."""
import argparse
import csv
import json

from .decisions import compare_pair, decide
from .policy import COLUMNS, assess_fallback


def read_history(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} has no column: {', '.join(missing)}")
        rows = [{c: int(row[c]) for c in COLUMNS} for row in reader]
    history = {c: [row[c] for row in rows] for c in COLUMNS}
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
    a.add_argument("--qubits", type=int, required=True)
    a.add_argument("--cx", type=int, required=True, help="number of two-qubit gates")
    a.add_argument("--history", help="CSV of past pairs with columns " + ", ".join(COLUMNS))
    a.add_argument("--threshold", type=float, default=0.60)
    a.add_argument("--max-risk", type=float, default=0.05)
    c = sub.add_parser("compare", help="compare a simulator run with a device run")
    c.add_argument("--sim", type=json.loads, required=True, help='counts, for example \'{"00": 39, "11": 61}\'')
    c.add_argument("--device", type=json.loads, required=True)
    c.add_argument("--event", required=True, help="outcome to count, for example 11")
    c.add_argument("--threshold", type=float, default=0.60)
    return p


def main(argv=None):
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        if a.command == "assess":
            history = read_history(a.history) if a.history else None
            result = assess_fallback(a.hits, a.shots, a.qubits, a.cx, history, a.threshold, a.max_risk)
        else:
            result = compare_pair(a.sim, a.device, a.event, a.threshold)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
