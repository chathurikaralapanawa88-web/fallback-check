"""ML pipeline: check data, train, evaluate, choose, save a version, use it and monitor it.

A learned model replaces the noise formula only when it is clearly better on later sessions.
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .decisions import decide
from .policy import MAX_MISFIT, assess_fallback
from .rules import NoiseFormula

LIMIT = 0.05
THRESHOLDS = np.arange(50, 91, 5) / 100
KEYS = ["machine", "session", "circuit"]
NUMBERS = ["sim", "device", "shots", "qubits", "cx", "outcomes"]
FEATURES = ["gap", "threshold", "shot_error", "qubits", "cx", "expected_gap", "expected_sd"]
CANDIDATES = {
    "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "forest": lambda: RandomForestClassifier(300, min_samples_leaf=5, random_state=0),
}


def load(path):
    """Return good rows, and bad rows with the reason. Session names must sort in time order."""
    d = pd.read_csv(path)
    missing = [c for c in KEYS + NUMBERS if c not in d]
    if missing:
        raise ValueError(f"{path} has no column: {', '.join(missing)}")
    n = d[NUMBERS].apply(pd.to_numeric, errors="coerce")
    checks = {
        "missing or not a whole number": (n.isna() | (n % 1 != 0)).any(axis=1) | d[KEYS].isna().any(axis=1),
        "shots, qubits or gates out of range": (n.shots <= 0) | (n.qubits < 1) | (n.cx < 0),
        "count outside 0 to shots": (n[["sim", "device"]].min(axis=1) < 0) | (n[["sim", "device"]].max(axis=1) > n.shots),
        "outcomes out of range": (n.outcomes < 1) | (n.outcomes >= 2.0 ** n.qubits),
        "duplicate run": d.duplicated(KEYS),
    }
    reason = pd.Series("", index=d.index)
    for name, failed in checks.items():
        reason[failed & (reason == "")] = name
    good = d[reason == ""].copy()
    good[NUMBERS] = n.loc[good.index].astype(int)
    return good.reset_index(drop=True), d.assign(reason=reason)[reason != ""]


def columns(d):
    return {c: d[c].to_numpy() for c in NUMBERS if c in d}


def make_features(d, past, thresholds=THRESHOLDS):
    """One row per run and threshold, from what is known before the device runs."""
    formula = NoiseFormula(spread=True).fit(columns(past))
    c, rows = columns(d), []
    mean, sd = formula._expected(c)
    for t in thresholds:
        formula.threshold = t
        rows.append(d.assign(run=d.index, threshold=t, gap=d.sim / d.shots - t, shot_error=1 / np.sqrt(d.shots),
                             expected_gap=mean - t, expected_sd=sd,
                             formula=np.maximum(formula.predict(c), 1 / (len(past) + 2))))
        if "device" in d:
            rows[-1]["wrong"] = (decide(d.sim, d.shots, t) != decide(d.device, d.shots, t)).astype(int)
    return pd.concat(rows, ignore_index=True)


def history_table(d):
    """Features for every session after the first, each from earlier sessions of its machine."""
    return pd.concat([make_features(g[g.session == s], g[g.session < s])
                      for _, g in d.groupby("machine") for s in sorted(g.session.unique())[1:]], ignore_index=True)


def fit(kind, table):
    return CANDIDATES[kind]().fit(table[FEATURES], table.wrong)


def learned_risk(model, table, runs):
    """Probability of a wrong decision. A short history cannot support a risk near zero."""
    return np.maximum(model.predict_proba(table[FEATURES])[:, 1], 1 / (runs + 2))


def walk_forward(table, sessions):
    """Predict each session with models trained on earlier sessions."""
    parts = []
    for s in sessions:
        past, now = table[table.session < s], table[table.session == s].copy()
        for kind in CANDIDATES:
            now[kind] = learned_risk(fit(kind, past), now, past.groupby("machine").run.nunique().min())
        parts.append(now)
    return pd.concat(parts, ignore_index=True)


def score(p, method):
    ok = p[method] < LIMIT
    wrong = int(p.wrong[ok].sum())
    return {"brier": round(float(((p[method] - p.wrong) ** 2).mean()), 4), "decisions": len(p),
            "accepted": int(ok.sum()), "accepted_wrong": wrong}


def brier_difference(p, method, repeats=2000, seed=0):
    """95% interval of the Brier score minus the formula's. Resamples whole runs."""
    diff = (p[method] - p.wrong) ** 2 - (p.formula - p.wrong) ** 2
    per_run = diff.groupby(p.run).mean().to_numpy()
    rng = np.random.default_rng(seed)
    means = per_run[rng.integers(0, len(per_run), (repeats, len(per_run)))].mean(axis=1)
    return [round(float(x), 4) for x in np.percentile(means, [2.5, 97.5])]


def gate(p):
    """Return the chosen method and the scores. The formula stays unless a model is clearly better."""
    report, passed = {"formula": score(p, "formula")}, []
    for kind in CANDIDATES:
        s = report[kind] = {**score(p, kind), "brier_minus_formula_95": brier_difference(p, kind)}
        s["passed"] = s["brier_minus_formula_95"][1] < 0 and s["accepted_wrong"] <= LIMIT * s["accepted"]
        if s["passed"]:
            passed.append((s["brier"], kind))
    return (min(passed)[1] if passed else "formula"), report


def versions(folder):
    return sorted((p for p in Path(folder).glob("v*") if p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))


def train(csv, folder="models"):
    """Run the pipeline on a CSV and save a new version. Return its card."""
    good, bad = load(csv)
    if good.empty or good.groupby("machine").session.nunique().min() < 3:
        raise ValueError("every machine needs at least 3 sessions")
    table = history_table(good)
    method, report = gate(walk_forward(table, sorted(table.session.unique())[1:]))
    old = versions(folder)
    version = int(old[-1].name[1:]) + 1 if old else 1
    out = Path(folder) / f"v{version}"
    out.mkdir(parents=True)
    good.to_csv(out / "data.csv", index=False)
    if method != "formula":
        joblib.dump(fit(method, table), out / "model.joblib")
    card = {"version": version, "method": method, "rows": len(good), "rejected": bad.reason.value_counts().to_dict(),
            "last_session": str(good.session.max()), "data_sha256": hashlib.sha256(Path(csv).read_bytes()).hexdigest(),
            "scores": report}
    (out / "card.json").write_text(json.dumps(card, indent=2) + "\n")
    return card


def latest(folder="models"):
    """Return the newest card, its data and its learned model, if any. Open only models you trained."""
    done = [p for p in versions(folder) if (p / "card.json").exists()]
    if not done:
        raise ValueError(f"no saved version in {folder}; run: fallback-check train")
    card = json.loads((done[-1] / "card.json").read_text())
    model = joblib.load(done[-1] / "model.joblib") if card["method"] != "formula" else None
    return card, pd.read_csv(done[-1] / "data.csv"), model


def assess_saved(saved, machine, hits, shots, qubits, cx, outcomes=1, threshold=0.60, controls=None):
    """Judge one simulator result with the saved version."""
    card, data, model = saved
    past = data[data.machine == machine]
    out = assess_fallback(hits, shots, qubits, cx, columns(past) if len(past) else None, threshold, LIMIT, outcomes, controls)
    if model is not None and out["risk"] is not None:
        if not THRESHOLDS[0] <= threshold <= THRESHOLDS[-1]:
            out.update(risk=None, status="ABSTAIN", reason="OUTSIDE_TRAINED_THRESHOLDS")
        else:
            new = pd.DataFrame([{"sim": hits, "shots": shots, "qubits": qubits, "cx": cx, "outcomes": outcomes}])
            risk = float(learned_risk(model, make_features(new, past, [threshold]), len(past))[0])
            low = risk < LIMIT
            out.update(risk=round(risk, 4), status="PROVISIONAL" if low else "RECHECK",
                       reason="RISK_BELOW_LIMIT" if low else "RISK_AT_OR_ABOVE_LIMIT")
    return {**out, "method": card["method"], "version": card["version"]}


def monitor(csv, folder="models"):
    """Compare each new session with the saved data. Drift means: check the machine, then train again."""
    good, bad = load(csv)
    _, data, _ = latest(folder)
    sessions = []
    for (machine, session), g in good.groupby(["machine", "session"]):
        past = data[data.machine == machine]
        row = {"machine": machine, "session": session, "runs": len(g), "misfit": None, "drift": None}
        if len(past):
            row["misfit"] = round(NoiseFormula(spread=True).fit(columns(past)).misfit(columns(g)), 2)
            row["drift"] = row["misfit"] > MAX_MISFIT
        sessions.append(row)
    return {"drift": any(r["drift"] for r in sessions), "rejected_rows": len(bad), "sessions": sessions}
