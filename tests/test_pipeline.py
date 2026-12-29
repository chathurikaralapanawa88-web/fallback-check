import json

import numpy as np
import pandas as pd
import pytest

from fallback_check import assess_fallback, pipeline
from fallback_check.cli import main

CSV = "data/real_devices.csv"
ASK = dict(machine="ibm_kingston", hits=8192, shots=8192, qubits=3, cx=2)
SICK = dict(sim=[8192], device=[1000], shots=[8192], qubits=[3], cx=[2], outcomes=[1])
WELL = {**SICK, "device": [7860]}


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    assert pipeline.train(CSV, folder)["version"] == 1
    assert pipeline.train(CSV, folder)["version"] == 2
    return folder


def test_bad_rows_are_rejected(tmp_path):
    d = pd.read_csv(CSV).astype(object)
    d.loc[0, "device"], d.loc[1, "shots"], d.loc[2, "cx"] = 9999999, 0, "many"
    pd.concat([d, d.iloc[[10]]]).to_csv(tmp_path / "x.csv", index=False)
    good, bad = pipeline.load(tmp_path / "x.csv")
    assert (len(good), len(bad)) == (249, 4) and "duplicate run" in set(bad.reason)


def test_features_never_use_later_sessions():
    good, _ = pipeline.load(CSV)
    changed = good.copy()
    changed.loc[changed.session >= "S05", "device"] = 0
    a, b = pipeline.history_table(good), pipeline.history_table(changed)
    early, cols = a.session <= "S05", ["expected_gap", "expected_sd", "formula"]
    pd.testing.assert_frame_equal(a.loc[early, cols], b.loc[early, cols])


def test_gate_needs_a_real_improvement():
    wrong = np.random.default_rng(0).integers(0, 2, 900)
    good, poor = np.where(wrong, 0.9, 0.01), np.full(900, 0.5)
    p = pd.DataFrame({"run": np.arange(900) // 9, "wrong": wrong, "formula": poor, "logistic": good, "forest": poor})
    assert pipeline.gate(p)[0] == "logistic"
    assert pipeline.gate(p.assign(formula=good, logistic=poor))[0] == "formula"


def test_controls():
    d = pd.read_csv(CSV)
    history = d[d.machine == "ibm_kingston"]
    ask = lambda controls: assess_fallback(8192, 8192, 3, 2, history, controls=controls)["reason"]
    assert ask(WELL) == "RISK_BELOW_LIMIT"
    assert ask(SICK) == "CONTROLS_FAILED"


def test_saved_version(models):
    saved = pipeline.latest(models)
    assert saved[0]["version"] == 2 and saved[0]["method"] == "formula"
    assert pipeline.assess_saved(saved, **ASK)["status"] == "PROVISIONAL"
    assert pipeline.assess_saved(saved, **{**ASK, "machine": "other"})["reason"] == "NO_HISTORY"


def test_learned_model_can_be_saved_and_used(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "gate", lambda p: ("logistic", {}))
    pipeline.train(CSV, tmp_path)
    saved = pipeline.latest(tmp_path)
    out = pipeline.assess_saved(saved, **ASK)
    assert out["method"] == "logistic" and 0 < out["risk"] < 1
    assert pipeline.assess_saved(saved, **ASK, threshold=0.95)["reason"] == "OUTSIDE_TRAINED_THRESHOLDS"


def test_monitor_finds_the_known_bad_day(tmp_path, capsys):
    d = pd.read_csv(CSV)
    d[d.session <= "S04"].to_csv(tmp_path / "old.csv", index=False)
    d[d.session == "S05"].to_csv(tmp_path / "new.csv", index=False)
    folder = str(tmp_path / "models")
    main(["train", str(tmp_path / "old.csv"), "--models", folder])
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        main(["monitor", str(tmp_path / "new.csv"), "--models", folder])
    assert stop.value.code == 2
    assert [s["machine"] for s in json.loads(capsys.readouterr().out)["sessions"] if s["drift"]] == ["iqm_garnet"]


def test_api(models, monkeypatch):
    from fastapi.testclient import TestClient

    from fallback_check.api import app
    monkeypatch.setenv("FALLBACK_MODELS", str(models))
    ask = TestClient(app).post
    sick = {k: v[0] for k, v in SICK.items()}
    assert ask("/assess", json=ASK).json()["status"] == "PROVISIONAL"
    assert ask("/assess", json={**ASK, "controls": [sick]}).json()["reason"] == "CONTROLS_FAILED"
    assert ask("/assess", json={**ASK, "hits": 9000}).status_code == 422
