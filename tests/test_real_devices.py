import importlib.util
from pathlib import Path

import numpy as np

from fallback_check import NoiseFormula

FILE = Path(__file__).parents[1] / "experiments" / "check_real_devices.py"


def load_check():
    spec = importlib.util.spec_from_file_location("check_real_devices", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_device_results():
    check = load_check()
    got = {name: check.test_device(rows).tolist() for name, rows in check.load().items()}
    assert got == {"ibm_kingston": [48, 13, 32, 0], "ibm_marrakesh": [48, 17, 28, 0], "iqm_garnet": [48, 20, 24, 1]}


def test_spread_is_recovered():
    rng = np.random.default_rng(5)
    n = 4000
    d = {"shots": np.full(n, 10000), "qubits": rng.integers(2, 6, n), "cx": rng.integers(1, 80, n)}
    d["sim"] = d["shots"].copy()
    keep = np.exp(-(0.01 * d["cx"] + 0.01 * d["qubits"]) * rng.normal(1, 0.2, n))
    floor = 2.0 ** -d["qubits"]
    d["device"] = rng.binomial(d["shots"], np.clip(keep + (1 - keep) * floor, 0, 1))
    assert abs(NoiseFormula(spread=True).fit(d).spread_ - 0.2) < 0.02
    assert NoiseFormula().fit(d).spread_ == 0
