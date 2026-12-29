"""Compare learned models with simple rules. See docs/STUDY_PLAN.md."""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # one thread per worker process

import numpy as np

from fallback_check import NoiseFormula, RiskModel, scaled_distance_risk
from fallback_check.decisions import decide
from fallback_check.noise import make_pairs
from scipy.stats import binom

NOISE = [0, 0.005, 0.01, 0.02, 0.04]
SIZES = [24, 48, 96, 200, 400, 800, 1600, 3200]
COVERAGE = 0.80
TEST_SETTINGS = 1000


def accepted_error(risk, disagree, tie_break):
    k = int(COVERAGE * len(risk))
    order = np.lexsort((tie_break, risk))[:k]
    return 100 * disagree[order].mean()


def true_risk(d):
    need = np.ceil(0.60 * d["shots"] - 1e-9)
    yes = binom.sf(need - 1, d["shots"], d["p_device"])
    return np.where(decide(d["sim"], d["shots"]), 1 - yes, yes)


def one_repeat(job):
    level, repeat, sizes, turn = job
    # The seed belongs to the job, so the worker count cannot change a result.
    rng = np.random.default_rng([2026, int(level * 10000), repeat])
    train = make_pairs(rng, max(sizes) // 4, level, over_rotation=turn)
    test = make_pairs(rng, TEST_SETTINGS, level, over_rotation=turn)
    y, tie = test["disagree"], rng.random(4 * TEST_SETTINGS)
    simple = scaled_distance_risk(test["sim"], test["shots"])
    row = lambda size, method, value, brier="", fell_back=0: [level, repeat, size, method, value, brier, fell_back]
    rows = [row(0, "accept_all", 100 * y.mean()),
            row(0, "distance", accepted_error(-np.abs(test["sim"] / test["shots"] - 0.60).round(9), y, tie)),
            row(0, "scaled_distance", accepted_error(simple, y, tie)),
            row(0, "best_possible", accepted_error(true_risk(test), y, tie))]
    for size in sizes:
        part = {k: v[:size] for k, v in train.items()}
        for method in ("noise_formula", "logistic", "forest"):
            model = NoiseFormula() if method == "noise_formula" else RiskModel(method, seed=repeat)
            try:
                risk = model.fit(part).predict(test)
                rows.append(row(size, method, accepted_error(risk, y, tie), np.mean((risk - y) ** 2)))
            except ValueError:
                rows.append(row(size, method, accepted_error(simple, y, tie), fell_back=1))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--noise", type=float, nargs="+", default=NOISE)
    p.add_argument("--over-rotation", type=float, default=0.0)
    p.add_argument("--out", default="results/study.csv")
    a = p.parse_args()
    jobs = [(level, r, SIZES, a.over_rotation) for level, r in product(a.noise, range(a.repeats))]
    with ProcessPoolExecutor(a.workers) as pool, open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["noise", "repeat", "train_pairs", "method", "accepted_error_pct", "brier", "fell_back"])
        for rows in pool.map(one_repeat, jobs):
            w.writerows(rows)
    print(f"{len(jobs)} repeats written to {a.out}")


if __name__ == "__main__":
    main()
