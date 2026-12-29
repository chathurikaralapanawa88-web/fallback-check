"""Check the policy: how often are PROVISIONAL decisions wrong?"""
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

from fallback_check import NoiseFormula
from fallback_check.noise import make_pairs
from fallback_check.policy import MAX_MISFIT

DEVICES = [(0, 0), (0.005, 0), (0.01, 0), (0.02, 0), (0.04, 0), (0.01, 0.05), (0.01, 0.1), (0.01, 0.2)]
SIZES = [24, 96, 400]
REPEATS = 200
MAX_RISK = 0.05


def one(job):
    (noise, turn), size, repeat = job
    rng = np.random.default_rng([8, int(noise * 10000), int(turn * 100), size, repeat])
    past = make_pairs(rng, size // 4, noise, over_rotation=turn)
    new = make_pairs(rng, 250, noise, over_rotation=turn)
    formula = NoiseFormula().fit(past)
    accept = formula.predict(new) < MAX_RISK
    return formula.misfit(past), accept.sum(), new["disagree"][accept].sum()


if __name__ == "__main__":
    print("noise  turn  pairs | misfit median, 95th pct | abstain % | accepted % | wrong % of accepted")
    with ProcessPoolExecutor() as pool:
        for device, size in product(DEVICES, SIZES):
            r = np.array(list(pool.map(one, [(device, size, i) for i in range(REPEATS)])))
            keep = r[r[:, 0] <= MAX_MISFIT]
            wrong = lambda x: 100 * x[:, 2].sum() / max(x[:, 1].sum(), 1)
            print(f"{device[0]:<6} {device[1]:<5} {size:<5} | {np.median(r[:, 0]):.2f} {np.percentile(r[:, 0], 95):.2f} | "
                  f"{100 * (1 - len(keep) / len(r)):5.1f} | {keep[:, 1].mean() / 10 if len(keep) else 0:5.1f} | "
                  f"{wrong(keep) if len(keep) else float('nan'):.2f} (without the fit check {wrong(r):.2f})", flush=True)
