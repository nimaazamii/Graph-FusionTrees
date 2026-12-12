"""Shared command-line helpers."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from fusiontrees import data as D  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--train_json", default="data/train_data_points-v2.1-64.json.gz")
    ap.add_argument("--test_json", default="data/test_data_points-v2.1-64.json.gz")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--max_patients", type=int, default=0, help="debug: keep a random subset of patients")
    return ap


def load_all(a):
    """Read both released files, pool them and assign whole patients to train / validation / test."""
    d = D.concat(D.load_json(a.train_json), D.load_json(a.test_json))
    if a.max_patients:
        import numpy as np
        keep = np.random.default_rng(0).choice(np.unique(d["pat"]), a.max_patients, replace=False)
        m = np.isin(d["pat"], keep)
        d = {k: v[m] for k, v in d.items()}
    return d, D.patient_split(d, a.seed)
