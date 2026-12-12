#!/usr/bin/env python
"""Ablation of the main components on the validation split."""
import os

import pandas as pd
from _common import base_parser, load_all

from fusiontrees.ablation import run_ablation
from fusiontrees.pipeline import Config

if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--config", default="configs/pooled.json")
    a = ap.parse_args()
    d, splits = load_all(a)
    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.DataFrame(run_ablation(d, splits, Config.from_json(a.config), a.n_jobs))
    df.to_csv(os.path.join(a.out_dir, "ablation.csv"), index=False)
    print(df.round(2).to_string(index=False))
