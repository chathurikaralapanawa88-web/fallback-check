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
    formula = NoiseFormula(spread=True).fit(past)
    if formula.misfit(past) > MAX_MISFIT:
        return 1, 0, 0
    accept = formula.predict(new) < MAX_RISK
    return 0, accept.sum(), new["disagree"][accept].sum()


if __name__ == "__main__":
    print("noise  turn  pairs | abstain % | accepted % | wrong % of accepted")
    with ProcessPoolExecutor() as pool:
        for (noise, turn), size in product(DEVICES, SIZES):
            r = np.array(list(pool.map(one, [((noise, turn), size, i) for i in range(REPEATS)])))
            abstain, accepted, wrong = r.sum(0)
            print(f"{noise:<6} {turn:<5} {size:<5} | {100 * abstain / REPEATS:9.1f} | {accepted / (10 * REPEATS):10.1f} | {100 * wrong / max(accepted, 1):.2f}", flush=True)
