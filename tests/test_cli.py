import json

import numpy as np
import pytest

from fallback_check import assess_fallback
from fallback_check.cli import main, read_history
from fallback_check.noise import make_pairs

HISTORY = "examples/history.csv"


def run(capsys, *args):
    main([str(a) for a in args])
    return json.loads(capsys.readouterr().out)


def assess(capsys, hits, *extra, shots=1000):
    return run(capsys, "assess", "--hits", hits, "--shots", shots, "--qubits", 2, "--cx", 1, *extra)


def test_no_history_means_no_risk_value(capsys):
    r = assess(capsys, 800)
    assert (r["status"], r["reason"], r["risk"]) == ("ABSTAIN", "NO_HISTORY", None)


def test_clear_and_close_results(capsys):
    far = assess(capsys, 800, "--history", HISTORY)
    near = assess(capsys, 605, "--history", HISTORY)
    assert far["status"] == "PROVISIONAL" and far["decision"] and far["risk"] < 0.05
    assert near["status"] == "RECHECK" and near["risk"] >= 0.05


def test_unfamiliar_circuit(capsys):
    r = run(capsys, "assess", "--hits", 80, "--shots", 100, "--qubits", 5, "--cx", 4, "--history", HISTORY)
    assert r["reason"] == "OUTSIDE_HISTORY_QUBITS" and r["risk"] is None


def test_too_few_pairs_and_bad_fit():
    rng = np.random.default_rng(1)
    few = make_pairs(rng, 5, 0.01)
    assert assess_fallback(80, 100, 2, 1, few)["reason"] == "TOO_FEW_PAIRS"
    odd = make_pairs(rng, 50, 0.01, over_rotation=0.3)
    assert assess_fallback(80, 100, 2, 1, odd)["reason"] == "FORMULA_DOES_NOT_FIT"


def test_risk_is_never_below_what_the_history_supports(capsys):
    assert assess(capsys, 1000, "--history", HISTORY)["risk"] == round(1 / 42, 4)  # 40 pairs


def test_outcomes(capsys):
    r = assess(capsys, 800, "--history", HISTORY, "--outcomes", 2)
    assert r["risk"] is not None
    with pytest.raises(SystemExit):
        assess(capsys, 800, "--history", HISTORY, "--outcomes", 4)


def test_compare(capsys):
    r = run(capsys, "compare", "--sim", '{"11": 61, "00": 39}', "--device", '{"11": 59, "00": 41}', "--event", "11")
    assert r["disagree"] is True


def test_bad_input_stops(capsys, tmp_path):
    with pytest.raises(SystemExit):
        assess(capsys, 200, shots=100)
    bad = tmp_path / "bad.csv"
    bad.write_text("sim,shots\n1,2\n")
    with pytest.raises(ValueError, match="device"):
        read_history(bad)
