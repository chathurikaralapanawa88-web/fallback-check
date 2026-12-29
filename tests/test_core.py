import numpy as np
import pytest

from fallback_check import NoiseFormula, RiskModel, compare_pair, decide
from fallback_check.noise import event_probability, make_pairs, two_qubit_gates


def test_threshold_edge():
    assert decide([59, 60, 61], 100).tolist() == [False, True, True]
    assert decide([599, 600], 1000).tolist() == [False, True]


def test_bad_counts():
    with pytest.raises(ValueError):
        decide(101, 100)
    with pytest.raises(ValueError):
        compare_pair({}, {"1": 10}, "1")


def test_compare_pair():
    r = compare_pair({"11": 61, "00": 39}, {"11": 59, "00": 41}, "11")
    assert r["disagree"] and r["simulator"]["rate"] == 0.61


def test_no_noise_matches_formula():
    t = np.linspace(0.2, 3, 12)
    q, k = np.tile([1, 2, 3], 4), np.tile([0, 2, 4], 4)
    np.testing.assert_allclose(event_probability(t, q, k, np.zeros(12)), np.sin(t / 2) ** 2, atol=1e-12)


def test_noise_matches_qiskit_aer():
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    for n, k, e, t in [(1, 0, .02, 1.7), (2, 3, .02, 1.8), (3, 2, .04, 2.0)]:
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(depolarizing_error(e / 10, 1), ["ry"])
        nm.add_all_qubit_quantum_error(depolarizing_error(e, 2), ["cx"])
        c = QuantumCircuit(n)
        c.ry(t, 0)
        for q in range(n - 1):
            c.cx(q, q + 1)
        for _ in range(2 * k):
            c.cx(0, 1)
        c.save_probabilities()
        p = AerSimulator(method="density_matrix", noise_model=nm).run(c, optimization_level=0).result().data()["probabilities"]
        ones = np.array([bin(i).count("1") for i in range(2 ** n)])
        want = np.sum(p * (1 - 1.3 * e) ** ones * (.7 * e) ** (n - ones))
        got = event_probability([t], [n], [k], [e])[0]
        assert got == pytest.approx(want, abs=1e-9)


def test_pairs_repeat_with_seed_and_features_hide_device():
    a, b = (make_pairs(np.random.default_rng(3), 60, .02) for _ in range(2))
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert two_qubit_gates([1, 2, 3], [0, 1, 5]).tolist() == [0, 3, 12]
    model, formula = RiskModel().fit(a), NoiseFormula().fit(a)
    known = {k: a[k] for k in ("sim", "shots", "qubits", "cx")}
    for m in (model, formula):
        r = m.predict(known)  # works without any device result
        assert ((r >= 0) & (r <= 1)).all()


def test_model_refuses_one_class():
    d = make_pairs(np.random.default_rng(1), 5, 0)
    d["disagree"][:] = False
    with pytest.raises(ValueError):
        RiskModel().fit(d)
