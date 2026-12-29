"""Draw the main figure from results/summary.csv."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PANELS = [(0.0, 0.0, "No device noise"), (0.01, 0.0, "Noise 1%"),
          (0.01, 0.1, "Noise 1%, rotation error")]
STYLE = {"noise_formula": ("Noise formula", "#0B6E4F", "o", "-"),
         "forest": ("Random forest", "#C8553D", "s", "--"),
         "logistic": ("Logistic regression", "#6B7A99", "^", ":")}


def draw(summary, simple):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.1), sharey=True, layout="constrained")
    for ax, (noise, turn, title) in zip(axes, PANELS):
        part = summary[(summary.noise == noise) & (summary.over_rotation == turn)]
        for method, (name, color, marker, dash) in STYLE.items():
            g = part[part.method == method].sort_values("train_pairs")
            ax.fill_between(g.train_pairs, g.err_lo, g.err_hi, color=color, alpha=0.18, lw=0)
            ax.plot(g.train_pairs, g.error_pct, color=color, marker=marker, ls=dash, ms=4, lw=1.4, label=name)
        ax.axhline(simple[noise, turn], color="black", lw=1.1, ls="-.", label="Simple rule (no training)")
        ax.set_xscale("log")
        ax.set_xticks([24, 96, 400, 1600], ["24", "96", "400", "1.6k"])
        ax.minorticks_off()
        ax.set_xlim(19, 4100)
        ax.set_ylim(0, 6.2)
        ax.set_title(title)
        ax.grid(axis="y", color="#E3E3E3", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Wrong decisions among accepted (%)")
    axes[1].set_xlabel("Training pairs")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    return fig


def load(folder):
    folder = Path(folder)
    simple = {}
    for name, turn in (("study", 0.0), ("rotation_0.05", 0.05), ("rotation_0.10", 0.1)):
        d = pd.read_csv(folder / f"{name}.csv")
        for noise, value in d[d.method == "scaled_distance"].groupby("noise").accepted_error_pct.mean().items():
            simple[noise, turn] = value
    return pd.read_csv(folder / "summary.csv"), simple


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False})
    draw(*load(folder)).savefig(folder / "training_pairs.png", dpi=300)
