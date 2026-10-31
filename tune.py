"""Architecture and hyperparameter selection using validation AUC only.

Procedure (first `--n-folds` folds, test metrics are never printed):
  1. all six combinations of the View B hypergraph {knn_gip, assoc} and the decoder
     {dot, bilinear, mlp}, starting from the configuration `base_9c`;
  2. greedy search over K, emb_dim, gamma, margin, dropout, lr and wd on the best combination;
  3. ensemble of three models versus a single model.
Every evaluated configuration is kept in the log file, and the named configurations
are written to `<out-dir>/configs_<dataset>.json` (entry 'best' is the selected one).

Example:
    python tune.py --data-dir data --config configs/cdataset_configs.json
"""
import argparse
import json
import os

from chrl import Config, get_device, load_dataset, run_cv

R2_GRID = [
    ('K',       [5, 15]),
    ('emb_dim', [128, 512]),
    ('gamma',   [0.05, 0.3]),
    ('margin',  [0.2, 1.0]),
    ('dropout', [0.3, 0.5]),
    ('lr',      [3e-4]),
    ('wd',      [5e-5, 3e-4]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--dataset', default='Cdataset')
    ap.add_argument('--config', default='configs/cdataset_configs.json',
                    help='file that contains the starting configuration')
    ap.add_argument('--start', default='base_9c', help='name of the starting configuration')
    ap.add_argument('--n-folds', type=int, default=5, help='number of folds used for selection')
    ap.add_argument('--out-dir', default='results')
    args = ap.parse_args()

    data = load_dataset(args.data_dir, args.dataset)
    base = Config.from_json(args.config, args.start)
    device = get_device()
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, f'tuning_{args.dataset}.json')
    log = json.load(open(log_path)) if os.path.exists(log_path) else {}

    def evaluate(hp: dict) -> float:
        key = json.dumps(hp, sort_keys=True)
        if key not in log:
            r = run_cv(data, base.with_hp(**hp), 'full', device=device,
                       max_folds=args.n_folds, show_test=False)
            log[key] = dict(hp=hp, val_auc=r['val_auc_mean'], val_aucs=r['val_aucs'],
                            best_epochs=r['best_epochs'])
            with open(log_path, 'w') as f:
                json.dump(log, f, indent=2)
        return log[key]['val_auc']

    configs = {args.start: base.hp()}

    # 1) Architecture: all six combinations
    arch_val = {}
    for vb in ('knn_gip', 'assoc'):
        for dec in ('dot', 'bilinear', 'mlp'):
            name = f'{vb}+{dec}'
            configs[name] = dict(base.hp(), view_b_graph=vb, decoder=dec)
            arch_val[name] = evaluate(configs[name])
    print('\nArchitecture (validation AUC):')
    for name, v in sorted(arch_val.items(), key=lambda t: -t[1]):
        print(f'  {name:18s} {v:.4f}')
    arch_best = max(arch_val, key=arch_val.get)

    # 2) Greedy hyperparameter search on the best combination
    best_hp, best_val = dict(configs[arch_best]), arch_val[arch_best]
    for name, values in R2_GRID:
        for v in values:
            if v == best_hp[name]:
                continue
            hp = dict(best_hp, **{name: v})
            val = evaluate(hp)
            if val > best_val:
                best_val, best_hp = val, hp
        print(f'>>> {name} = {best_hp[name]}  (val AUC={best_val:.4f})')
    configs['best_single'] = dict(best_hp)

    # 3) Ensemble
    configs['best_ens3'] = dict(best_hp, n_ens=3)
    val_ens = evaluate(configs['best_ens3'])
    print(f'Ensemble of 3: val AUC={val_ens:.4f}  (single model: {best_val:.4f})')
    configs['best'] = dict(configs['best_ens3'] if val_ens > best_val else configs['best_single'])

    out = os.path.join(args.out_dir, f'configs_{args.dataset}.json')
    with open(out, 'w') as f:
        json.dump(configs, f, indent=2)
    print(f'Selected configuration: {configs["best"]}\nWritten to {out}')


if __name__ == '__main__':
    main()
