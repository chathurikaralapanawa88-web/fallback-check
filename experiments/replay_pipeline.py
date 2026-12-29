"""Treat sessions 4 to 7 of the real data as the future and print how each method did."""
from pathlib import Path

import numpy as np
import pandas as pd

from fallback_check import pipeline as P

FILE = Path(__file__).parents[1] / "data" / "real_devices.csv"


def replay():
    table = P.history_table(P.load(FILE)[0])
    sessions = sorted(table.session.unique())  # the first session has no features
    p = P.walk_forward(table, sessions[1:])
    parts, chosen = [], {}
    for s in sessions[2:]:
        chosen[s] = P.gate(p[p.session < s])[0]
        now = p[p.session == s]
        parts.append(now.assign(pipeline=now[chosen[s]]))
    return pd.concat(parts, ignore_index=True), chosen


def line(name, t):
    per = "  ".join(f"{m} {len(g)}/{g.wrong.sum()}" for m, g in t.groupby("machine"))
    print(f"{name:<22} accepted {len(t):4}  wrong {t.wrong.sum():3}   {per}")


if __name__ == "__main__":
    test, chosen = replay()
    print("chosen by the gate:", chosen)
    print("simulator always trusted:", test.wrong.sum(), "wrong of", len(test))
    for m in ("formula", *P.CANDIDATES, "pipeline"):
        line(m, test[test[m] < P.LIMIT])
        print(f"{'':<22} Brier {P.score(test, m)['brier']}, minus formula (95%): {P.brier_difference(test, m)}")

    # Each run is judged with other runs of the same machine and session as its controls.
    runs = test.drop_duplicates("run").copy()
    runs["z"] = (runs.device / runs.shots - runs.expected_gap - runs.threshold) / runs.expected_sd
    others = {r: g.z[g.run != r].to_numpy() for _, g in runs.groupby(["machine", "session"]) for r in g.run}
    ok = test[test.pipeline < P.LIMIT]
    for drop in (2, 3):
        line(f"11 controls, {drop} sd", ok[ok.run.map(lambda r: others[r].min() > -drop)])
    rng = np.random.default_rng(0)
    for n in (1, 3, 5):
        kept = [ok[ok.run.map({r: rng.choice(z, n, replace=False).min() > -2 for r, z in others.items()})] for _ in range(500)]
        print(f"{n} random controls, 2 sd: mean accepted {np.mean([len(k) for k in kept]):.0f}, "
              f"mean wrong {np.mean([k.wrong.sum() for k in kept]):.1f}")
