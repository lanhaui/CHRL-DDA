"""Ablation study: every variant uses the same folds, hyperparameters and pipeline.

Results are saved after each variant; re-running the script skips the variants that
are already in the output file (for the same configuration).

Example:
    python run_ablation.py --data-dir data
"""
import argparse
import json
import os

from scipy.stats import wilcoxon

from chrl import VARIANTS, Config, get_device, load_dataset, run_cv, save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--dataset', default='Cdataset')
    ap.add_argument('--config', default=None)
    ap.add_argument('--name', default='best')
    ap.add_argument('--variants', nargs='*', default=[v for v in VARIANTS if v != 'full'])
    ap.add_argument('--out-dir', default='results')
    args = ap.parse_args()

    data = load_dataset(args.data_dir, args.dataset)
    cfg = Config.from_json(args.config, args.name) if args.config else Config()
    device = get_device()
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f'ablation_{args.dataset}.json')

    results = {}
    if os.path.exists(path):
        with open(path) as f:
            results = {k: v for k, v in json.load(f).items() if v.get('hp') == cfg.hp()}
        print(f'Already done (same configuration): {list(results)}')

    for v in ['full'] + args.variants:
        if v not in results:
            results[v] = run_cv(data, cfg, v, device=device)
            save_json(results, path)

    full = results['full']
    print('=' * 92)
    print(f'{"Variant":20s} {"AUC":>16s} {"AUPR":>16s} {"dAUC (p)":>18s} {"dAUPR (p)":>18s}')
    print('-' * 92)
    for v in ['full'] + args.variants:
        r = results[v]
        cols = []
        for key in ('fold_aucs', 'fold_auprs'):
            if v == 'full':
                cols.append('--')
            else:
                d = sum(a - b for a, b in zip(r[key], full[key])) / len(full[key])
                cols.append(f'{d:+.4f} ({wilcoxon(full[key], r[key]).pvalue:.3f})')
        print(f"{v:20s} {r['auc_mean']:.4f}+-{r['auc_std']:.4f} {r['aupr_mean']:.4f}+-{r['aupr_std']:.4f} "
              f'{cols[0]:>18s} {cols[1]:>18s}')


if __name__ == '__main__':
    main()
