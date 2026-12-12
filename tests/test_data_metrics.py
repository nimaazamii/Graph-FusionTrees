import numpy as np

from fusiontrees import data as D
from fusiontrees.metrics import bootstrap_ci, ece, patient_summary, summary


def test_feature_dimension(toy):
    assert D.build_features(toy).shape[1] == 256 + 1 + 15


def test_split_is_patient_disjoint(toy):
    tr, va, te = D.patient_split(toy, 1)
    assert len(tr) + len(va) + len(te) == len(toy["y"])
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert not set(toy["pat"][a]) & set(toy["pat"][b])


def test_top_k_restriction(toy):
    x = D.build_features(toy)
    x16, r16 = D.restrict_top_k(x, toy["rank"], 16)
    assert (r16 > 0).sum(1).max() == 16 and (x16[:, :256] > 0).sum(1).max() == 16


def test_metrics_perfect_and_calibration():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    s = summary(y, p)
    assert s["accuracy"] == 100 and s["auc"] == 100
    assert 0 <= ece(y, p) < 0.25
    assert patient_summary(y, p, np.array(["a", "a", "b", "b"]))["accuracy"] == 100


def test_bootstrap_interval_contains_point(toy):
    rng = np.random.default_rng(0)
    p = np.clip(toy["y"] * 0.6 + rng.random(len(toy["y"])) * 0.4, 0, 1)
    lo, hi = bootstrap_ci(toy["y"], p, toy["pat"], "f1", n_boot=50)
    assert lo <= summary(toy["y"], p)["f1"] <= hi
