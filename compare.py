"""Paired comparison with baselines evaluated on the same test folds.

Each baseline file is a pickle with one (y_true, y_score) pair per fold, in the same
fold order as `results/fold_preds_<dataset>.pkl` written by run_cv.py. The script
checks that the test labels are identical fold by fold and reports the two-sided
paired Wilcoxon signed-rank test over the folds.

Example:
    python compare.py --ours results/fold_preds_Cdataset.pkl \
        --baseline MBiRW=baselines/fold_preds_MBiRW.pkl --baseline SCPMF=baselines/fold_preds_SCPMF.pkl
"""
import argparse
import pickle

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score


def load(path):
    with open(path, 'rb') as f:
        return [(np.asarray(t).astype(int), np.asarray(s, dtype=float)) for t, s in pickle.load(f)]


def fold_metrics(preds):
    return (np.array([roc_auc_score(t, s) for t, s in preds]),
            np.array([average_precision_score(t, s) for t, s in preds]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--baseline', action='append', default=[], help='NAME=path.pkl (repeatable)')
    args = ap.parse_args()

    ours = load(args.ours)
    o_auc, o_ap = fold_metrics(ours)
    print(f"{'Method':12s} {'AUC':>17s} {'AUPR':>17s}")
    print(f"{'CHRL-DDA':12s} {o_auc.mean():.4f} +- {o_auc.std():.4f}  {o_ap.mean():.4f} +- {o_ap.std():.4f}")
    for item in args.baseline:
        name, path = item.split('=', 1)
        base = load(path)
        assert len(base) == len(ours) and all(np.array_equal(a[0], b[0]) for a, b in zip(base, ours)), \
            f'{name}: test folds differ from ours'
        b_auc, b_ap = fold_metrics(base)
        print(f"{name:12s} {b_auc.mean():.4f} +- {b_auc.std():.4f}  {b_ap.mean():.4f} +- {b_ap.std():.4f}")
        for lab, x, y in (('AUC', o_auc, b_auc), ('AUPR', o_ap, b_ap)):
            d = x - y
            print(f'    vs {name} {lab:4s}: mean diff {d.mean():+.4f}, better in {(d > 0).sum()}/{len(d)} '
                  f'folds, p = {wilcoxon(x, y).pvalue:.4g}')


if __name__ == '__main__':
    main()
