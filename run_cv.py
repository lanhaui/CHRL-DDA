"""10-fold cross-validation of CHRL-DDA (main result of the paper).

Example:
    python run_cv.py --data-dir data --config configs/cdataset_configs.json --name best
"""
import argparse
import os
import pickle

import numpy as np

from chrl import Config, get_device, load_dataset, run_cv, save_json
from chrl.cv import jaccard_table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='data', help='folder with DiDrA.csv, DrugSim.csv, DiseaseSim.csv')
    ap.add_argument('--dataset', default='Cdataset')
    ap.add_argument('--config', default=None, help='JSON file of named configurations (default: built-in final configuration)')
    ap.add_argument('--name', default='best', help='configuration name inside --config')
    ap.add_argument('--out-dir', default='results')
    args = ap.parse_args()

    data = load_dataset(args.data_dir, args.dataset)
    cfg = Config.from_json(args.config, args.name) if args.config else Config()
    device = get_device()
    print(f'{args.dataset}: {data.n_drug} drugs, {data.n_disease} diseases, '
          f'{int(data.A.sum())} associations | device={device}')

    res = run_cv(data, cfg, 'full', device=device, keep_preds=True, verbose=True)
    res['jaccard_table'] = jaccard_table(res)

    os.makedirs(args.out_dir, exist_ok=True)
    save_json(res, os.path.join(args.out_dir, f'full_{args.dataset}.json'))
    with open(os.path.join(args.out_dir, f'fold_preds_{args.dataset}.pkl'), 'wb') as f:
        pickle.dump([(np.asarray(t), np.asarray(s)) for t, s in res['fold_preds']], f)

    print('=' * 60)
    print(f"AUC  = {res['auc_mean']:.4f} +- {res['auc_std']:.4f}")
    print(f"AUPR = {res['aupr_mean']:.4f} +- {res['aupr_std']:.4f}")
    print(f"Fold AUC: {[round(v, 4) for v in res['fold_aucs']]}")
    print(f"Best epochs: {res['best_epochs']}")
    print(f'Results written to {args.out_dir}/')


if __name__ == '__main__':
    main()
