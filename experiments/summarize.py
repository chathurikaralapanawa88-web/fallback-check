"""Average the repeats and compare each method with the simple rule."""
from pathlib import Path

import numpy as np
import pandas as pd

FILES = {"study.csv": 0.0, "rotation_0.05.csv": 0.05, "rotation_0.10.csv": 0.1}


def summarize(d):
    simple = d[d.method == "scaled_distance"].set_index(["noise", "repeat"]).accepted_error_pct
    rng, rows = np.random.default_rng(0), []
    for (noise, method, size), g in d[d.train_pairs > 0].groupby(["noise", "method", "train_pairs"]):
        error = g.set_index("repeat").accepted_error_pct.sort_index()
        diff = (error - simple.loc[noise]).to_numpy()
        error = error.to_numpy()
        pick = rng.integers(0, len(diff), (4000, len(diff)))
        rows.append([noise, method, size, error.mean(), *np.percentile(error[pick].mean(1), [2.5, 97.5]),
                     diff.mean(), *np.percentile(diff[pick].mean(1), [2.5, 97.5])])
    return pd.DataFrame(rows, columns="noise method train_pairs error_pct err_lo err_hi diff diff_lo diff_hi".split())


def first_win(g):
    """Smallest size from which every interval of the difference is below zero."""
    g = g.sort_values("train_pairs")
    ok = (g.diff_hi < 0).to_numpy()[::-1].cumprod()[::-1].astype(bool)
    return str(g.train_pairs[ok].min()) if ok.any() else "never"


if __name__ == "__main__":
    folder = Path("results")
    parts = [summarize(pd.read_csv(folder / f)).assign(over_rotation=turn) for f, turn in FILES.items()]
    s = pd.concat(parts)
    s.round(4).to_csv(folder / "summary.csv", index=False)
    print("Training pairs needed to beat the simple rule")
    print(s.groupby(["over_rotation", "noise", "method"])[["train_pairs", "diff_hi"]].apply(first_win).unstack().to_string())
