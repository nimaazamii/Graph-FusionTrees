import pytest

torch = pytest.importorskip("torch")

from fusiontrees import data as D  # noqa: E402
from fusiontrees.pipeline import Config, run_scope  # noqa: E402


def test_pipeline_runs_end_to_end(toy, tmp_path):
    cfg = Config(scope="ALL", folds=2, epochs=2, patience=2, seeds=1, et_trees=20)
    cfg.nn.update(bs=256, d=16, hidden=32)
    cfg.trees.update(leaves=7, mcs=5)
    res = run_scope(toy, D.patient_split(toy, 1), cfg, str(tmp_path), n_jobs=1, log=lambda s: None)
    assert 0 <= res["test_sample"]["auc"] <= 100 and res["test_patient"]["n"] > 0
    assert (tmp_path / "ALL" / "result.json").exists()
