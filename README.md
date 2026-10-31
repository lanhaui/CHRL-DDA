# CHRL-DDA

Code for **"Contrastive Hypergraph Representation Learning with Adaptive Fusion for
Drug–Disease Association Prediction"**.

CHRL-DDA encodes a similarity view and an association view of drugs and diseases with
residual hypergraph convolutional networks, aligns them with intra-modal and cross-modal
contrastive objectives, fuses them with per-node attention, periodically rebuilds the
similarity-view hypergraphs from learned similarities, and scores drug–disease pairs with
a pair-wise MLP decoder averaged over three models.

## Repository structure

```
chrl/                 library code
  config.py           all settings; the defaults are the final configuration of the paper
  data.py             dataset loading
  hypergraph.py       GIP kernel, K-NN and association hypergraphs, propagation operator
  splits.py           leakage-free 10-fold splits (test folds shared with the baselines)
  features.py         per-fold features and operators (built from training associations only)
  model.py            CHRL-DDA network and the modules used by the ablation variants
  losses.py           prediction, reconstruction, intra-modal and cross-modal losses
  train.py            dynamic hypergraph update and training of one model on one fold
  cv.py               cross-validation driver and ablation variants
configs/
  cdataset_configs.json   every named configuration of the selection procedure ('best' = final)
data/                 Cdataset (DiDrA.csv, DrugSim.csv, DiseaseSim.csv) and name dictionaries
predictions/          per-fold test labels and scores of CHRL-DDA and of the three baselines
run_cv.py             main result (10-fold cross-validation)
run_selection.py      test results of the configurations examined during selection
run_ablation.py       ablation study
tune.py               architecture and hyperparameter selection on validation data
compare.py            paired Wilcoxon tests against baseline predictions on the same folds
case_study.py         final model trained on all associations and top-ranked candidates
```

## Installation

Python 3.9 or later.

```bash
pip install -r requirements.txt
```

A CUDA GPU is recommended. The final configuration (three models per fold, ten folds,
800 epochs) takes about 15 minutes on a single Colab GPU.

## Data

`data/` contains Cdataset (Gottlieb et al., 2011; Luo et al., 2016):

| File | Content |
|---|---|
| `DiDrA.csv` | disease × drug association matrix (409 × 663, 2,532 associations) |
| `DrugSim.csv` | drug–drug similarity (663 × 663) |
| `DiseaseSim.csv` | disease–disease similarity (409 × 409) |
| `drug_dict.csv`, `disease_dict.csv` | row index → DrugBank / OMIM identifier and name |

## Reproducing the paper

| Paper | Command |
|---|---|
| Main result (per-fold table, ROC/PR curves) | `python run_cv.py` |
| Comparison with baselines | `python compare.py --ours predictions/fold_preds_CHRL-DDA.pkl --baseline CFDSAEDDA=predictions/fold_preds_CFDSAEDDA.pkl --baseline MBiRW=predictions/fold_preds_MBiRW.pkl --baseline SCPMF=predictions/fold_preds_SCPMF.pkl` |
| Architecture selection (test results) | `python run_selection.py` |
| Ablation study | `python run_ablation.py` |
| Case studies (lung cancer = 189, breast cancer = 24) | `python case_study.py --diseases 189 24 --drug-dict data/drug_dict.csv --disease-dict data/disease_dict.csv` |
| Selection procedure itself (validation AUC only) | `python tune.py` |

All scripts write their outputs to `results/`. `run_ablation.py`, `run_selection.py` and
`tune.py` save after every configuration and skip finished ones when restarted.

### Protocol

* 10-fold cross-validation over the known associations; each fold keeps about 81 % of the
  associations for training, 9 % for validation and 10 % for testing, with 1:1 sampled
  negatives for validation and testing.
* The test folds are identical to those used to re-evaluate the baselines, so results can be
  compared fold by fold.
* GIP profiles, interaction-profile features and association hypergraphs are rebuilt in every
  fold from the training associations only; validation and test pairs are also excluded from
  the negatives used in training. `chrl/splits.py` asserts these conditions for every fold.
* Checkpoints, architecture and hyperparameters are selected on validation AUC; test metrics
  are computed only after the best validation checkpoint has been restored.

### Expected results (Cdataset, seed 42)

| | AUC | AUPR |
|---|---|---|
| CHRL-DDA | 0.9464 ± 0.0104 | 0.9552 ± 0.0077 |

Small differences can occur across GPU models and library versions because some CUDA
operations are not deterministic.

## Per-fold predictions

`predictions/` holds, for each method, a pickle with one `(y_true, y_score)` pair per test
fold, in the fold order of `chrl/splits.py`. `fold_preds_CHRL-DDA.pkl` is the output of
`run_cv.py`; the baseline files were produced by our re-implementations of MBiRW, SCPMF and
CFDSAEDDA on the same folds. `compare.py` checks that the test labels match fold by fold
before running the paired tests.

## Configuration

Settings are defined in `chrl/config.py`. Any named configuration of
`configs/cdataset_configs.json` can be used with `--config configs/cdataset_configs.json
--name <name>`, for example `--name base_9c` for the initial design.
