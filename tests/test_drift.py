import numpy as np
import pandas as pd

from src.drift import psi, run_drift_check
from src import config as C


def test_psi_identical_is_near_zero():
    x = np.random.default_rng(0).normal(size=2000)
    assert psi(x, x) < 1e-6


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(0, 1, 2000), rng.normal(1.5, 1, 2000)) > 0.2


def test_drift_check_branching(tmp_path):
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({f: rng.normal(0, 1, 500) for f in C.FEATURES})
    same = pd.DataFrame({f: rng.normal(0, 1, 500) for f in C.FEATURES})
    moved = same + 2.0
    ref.to_csv(tmp_path / "r.csv", index=False); same.to_csv(tmp_path / "s.csv", index=False); moved.to_csv(tmp_path / "m.csv", index=False)
    assert not run_drift_check(0.2, "psi", tmp_path / "r.csv", tmp_path / "s.csv", write_report=False)["drift_detected"]
    assert run_drift_check(0.2, "psi", tmp_path / "r.csv", tmp_path / "m.csv", write_report=False)["drift_detected"]
    assert run_drift_check(None, "ks", tmp_path / "r.csv", tmp_path / "m.csv", write_report=False)["drift_detected"]
    assert run_drift_check(None, "mean_shift", tmp_path / "r.csv", tmp_path / "m.csv", write_report=False)["drift_detected"]
