import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@pytest.fixture(scope="session")
def toy():
    """Small synthetic cohort: 3 assays, 60 patients, 12 samples each, weak class signal in a few motifs."""
    rng = np.random.default_rng(0)
    rank, q, div, y, pat, ds = [], [], [], [], [], []
    names = ["5hmc_Lungcancer_control", "WGBS_WGBS_cuhk", "target_BS_HCC_control"]
    for p in range(60):
        cls, assay = p % 2, names[p % 3]
        for _ in range(12):
            v = np.zeros(256, np.float32)
            top = rng.choice(256, 64, replace=False)
            if cls:
                top[:3] = [10, 20, 30]
            v[top] = 64 - np.arange(64)
            rank.append(v)
            q.append(rng.permutation([1, 2, 3, 4]))
            div.append(rng.random())
            y.append(cls)
            pat.append(f"p{p}")
            ds.append(assay)
    return dict(rank=np.array(rank), q=np.array(q, np.int8), div=np.array(div, np.float32), y=np.array(y),
                pat=np.array(pat), ds=np.array(ds))
