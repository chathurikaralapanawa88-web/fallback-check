"""Learned risk models. Inputs are known before the device runs."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(d, threshold=0.60):
    root = np.sqrt(d["shots"])
    gap = d["sim"] / d["shots"] - threshold
    return np.column_stack([gap, np.abs(gap), gap * root, np.abs(gap) * root, root,
                            d["qubits"], d["cx"], d["cx"] * root])


class RiskModel:
    def __init__(self, kind="logistic", threshold=0.60, seed=0):
        self.threshold = threshold
        if kind == "logistic":
            self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        elif kind == "forest":
            self.model = RandomForestClassifier(100, min_samples_leaf=5, random_state=seed)
        else:
            raise ValueError(f"unknown model: {kind}")

    def fit(self, d):
        y = np.asarray(d["disagree"], dtype=int)
        if min(y.sum(), len(y) - y.sum()) < 2:
            raise ValueError("need at least 2 disagreements and 2 agreements")
        self.model.fit(features(d, self.threshold), y)
        return self

    def predict(self, d):
        return self.model.predict_proba(features(d, self.threshold))[:, 1]
