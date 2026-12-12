# FusionTrees

Graph-informed neural representation fusion and leakage-free ensemble learning for cancer detection from cell-free DNA (cfDNA) fragment-end signatures.

![Pipeline](docs/pipeline.png)

## Overview

Each sample is described by its ranked end-motif profile (M = 256 four-mer motifs, top-k = 64), four-mer composition and a diversity score.

1. **Two-branch network** – a dense branch and a label-free heterogeneous-graph GCN branch (motif, sample and query nodes; IDF weighting, positive PMI, symmetric normalisation), combined by an adaptive gate and trained with three heads.
2. **Leakage-free cross-fitting** – patient-grouped K = 4 folds produce out-of-fold network outputs (meta-features) for training samples; test-time meta-features are the average over fold models.
3. **Tree ensemble** – LightGBM GBDT, LightGBM extra-trees and scikit-learn ExtraTrees on the input features plus meta-features, averaged.
4. **Two-stage protocol** – stage 1 fits on train and selects the number of boosting rounds on validation; stage 2 refits on train + validation (rounds x 1.15) and predicts the test set once.

Patients never appear in more than one of train / validation / test; duplicate profiles are merged into one group before splitting.

## Installation

```bash
pip install -r requirements.txt
pip install -e .
pytest            # unit and smoke tests (synthetic data)
```

## Data

Place the two released files in `data/`:

```
data/train_data_points-v2.1-64.json.gz
data/test_data_points-v2.1-64.json.gz
```

Both files are pooled and re-split by patient (70 / 15 / 15 %, stratified by assay and class).

## Usage

```bash
# pooled model (all assays, assay indicator as an input)
python scripts/run_pipeline.py --configs configs/pooled.json --out_dir results

# per-assay models
python scripts/run_pipeline.py \
    --configs configs/5hmc_Lungcancer_control.json configs/WGBS_WGBS_cuhk.json configs/target_BS_HCC_control.json \
    --out_dir results

# optional: validation-only random search, ablation, figures
python scripts/tune.py --config configs/pooled.json --out configs/tuned.json
python scripts/run_ablation.py --config configs/pooled.json
python scripts/make_figures.py --run_dir results/ALL --out_dir figures
```

Use `--max_patients 120` for a quick debugging run. Every run writes `result.json` (sample- and patient-level metrics), `test_predictions.npz` and `training_history.csv` to `results/<scope>/`.

## Repository layout

| Path | Content |
|---|---|
| `src/fusiontrees/data.py` | loading, feature construction, patient-grouped splitting |
| `src/fusiontrees/graph.py` | heterogeneous graph construction |
| `src/fusiontrees/models.py` | two-branch network, gate, training loop |
| `src/fusiontrees/crossfit.py` | patient-grouped cross-fitting |
| `src/fusiontrees/trees.py` | tree ensemble |
| `src/fusiontrees/pipeline.py` | configuration and two-stage protocol |
| `src/fusiontrees/metrics.py` | sample/patient metrics, calibration, bootstrap intervals |
| `src/fusiontrees/tuning.py`, `ablation.py` | optional search and ablation |
| `configs/` | selected hyperparameters per scope |
| `scripts/` | command-line entry points |
| `tests/` | unit and smoke tests |

## Notes

* Hyperparameters in `configs/` were selected using the validation split; the test split is used once per scope.
* Results depend on library versions and hardware; set `--seed` to change the split.
* SHAP, t-SNE and cross-dataset analyses are not included in this release.

## Citation

```
Azami N., Azami P., Ghanbari Sorkhi A.
Graph-Informed Neural Representation Fusion and Leakage-Free Ensemble Learning
for Cancer Detection from Cell-Free DNA Fragment-End Signatures.
```

## License

MIT
