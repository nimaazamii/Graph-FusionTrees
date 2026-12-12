#!/usr/bin/env python
"""Train and evaluate FusionTrees.

    python scripts/run_pipeline.py --train_json data/train_data_points-v2.1-64.json.gz \
        --test_json data/test_data_points-v2.1-64.json.gz --configs configs/pooled.json --out_dir results
"""
from _common import base_parser, load_all

from fusiontrees.pipeline import Config, run_scope

if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--configs", nargs="+", default=["configs/pooled.json"],
                    help="one JSON file per scope (pooled data or a single assay)")
    a = ap.parse_args()
    d, splits = load_all(a)
    for path in a.configs:
        run_scope(d, splits, Config.from_json(path), a.out_dir, a.n_jobs)
