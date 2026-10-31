"""Test results of the configurations examined during selection (Table "Architecture
Selection" of the paper). The configurations were chosen on validation data by
tune.py; this script only reports them on the ten test folds.

Example:
    python run_selection.py --data-dir data --config configs/cdataset_configs.json
"""
import argparse
import json
import os

from scipy.stats import wilcoxon

from chrl import Config, get_device, load_dataset, run_cv, save_json

DEFAULT_NAMES = ['knn_gip+dot', 'knn_gip+bilinear', 'knn_gip+mlp',
                 'assoc+dot', 'assoc+bilinear', 'assoc+mlp', 'best_single', 'best']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--dataset', default='Cdataset')
    ap.add_argument('--config', default='configs/cdataset_configs.json')
    ap.add_argument('--names', nargs='*', default=DEFAULT_NAMES)
    ap.add_argument('--out-dir', default='results')
    args = ap.parse_args()

    data = load_dataset(args.data_dir, args.dataset)
    device = get_device()
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f'selection_{args.dataset}.json')
    results = json.load(open(path)) if os.path.exists(path) else {}

    for name in args.names:
        cfg = Config.from_json(args.config, name)
        if name not in results or results[name].get('hp') != cfg.hp():
            results[name] = run_cv(data, cfg, 'full', device=device)
            save_json(results, path)

    ref = results[args.names[-1]]
    print('=' * 84)
    print(f'{"Configuration":18s} {"val AUC":>8s} {"test AUC":>16s} {"test AUPR":>16s} '
          f'{"p vs " + args.names[-1]:>14s}')
    for name in args.names:
        r = results[name]
        p = '--' if name == args.names[-1] else f"{wilcoxon(ref['fold_aucs'], r['fold_aucs']).pvalue:.3f}"
        print(f"{name:18s} {r['val_auc_mean']:8.4f} {r['auc_mean']:.4f}+-{r['auc_std']:.4f} "
              f"{r['aupr_mean']:.4f}+-{r['aupr_std']:.4f} {p:>14s}")


if __name__ == '__main__':
    main()
