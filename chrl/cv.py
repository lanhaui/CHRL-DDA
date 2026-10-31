"""Cross-validation driver shared by the full model, the ablations and the tuning."""
import json
import random
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import Config
from .data import DDAData
from .features import build_fold_inputs
from .model import CHRL_DDA, FirstViewOnly, HGCN_NoSkipLN, MeanFusion
from .splits import make_fold_splits
from .train import train_one_fold

# Ablation variants: what each one changes with respect to the full model.
VARIANTS = {
    'full':               {},
    'w/o CL':             dict(loss={'gamma': 0.0, 'delta': 0.0}),
    'w/o HGCN':           dict(graph='gcn', no_dynamic=True),
    'w/o AVF':            dict(fusion='mean'),
    'w/o skip+LN':        dict(encoder='noskipln'),
    'w/o DV':             dict(view_B='A'),
    'View B = random':    dict(view_B='random'),
    'w/o DU':             dict(no_dynamic=True),
    'Single view w/o DU': dict(fusion='first', loss={'gamma': 0.0}, no_dynamic=True),
}


def build_model(data: DDAData, inp: dict, cfg: Config, variant_cfg: dict) -> CHRL_DDA:
    model = CHRL_DDA(data.n_drug, data.n_disease, inp['X_dA'].shape[1], inp['X_disA'].shape[1],
                     hid_dim=cfg.hid_dim, emb_dim=cfg.emb_dim, dropout=cfg.dropout,
                     decoder=cfg.decoder)
    if variant_cfg.get('fusion') == 'mean':
        model.fusion_drug, model.fusion_disease = MeanFusion(), MeanFusion()
    elif variant_cfg.get('fusion') == 'first':
        model.fusion_drug, model.fusion_disease = FirstViewOnly(), FirstViewOnly()
    if variant_cfg.get('encoder') == 'noskipln':
        model.hgcn_drug_A = HGCN_NoSkipLN(inp['X_dA'].shape[1], cfg.hid_dim, cfg.emb_dim)
        model.hgcn_drug_B = HGCN_NoSkipLN(inp['X_dB'].shape[1], cfg.hid_dim, cfg.emb_dim)
        model.hgcn_disease_A = HGCN_NoSkipLN(inp['X_disA'].shape[1], cfg.hid_dim, cfg.emb_dim)
        model.hgcn_disease_B = HGCN_NoSkipLN(inp['X_disB'].shape[1], cfg.hid_dim, cfg.emb_dim)
    return model


def run_cv(data: DDAData, cfg: Config, variant: str = 'full', device='cpu', splits=None,
           max_folds=None, keep_preds=False, show_test=True, verbose=False) -> dict:
    """Run k-fold cross-validation for one configuration and one variant.

    max_folds : only run the first folds (used by the tuning, which reads validation AUC only).
    keep_preds: also return the test labels and scores of every fold.
    """
    vcfg = VARIANTS[variant]
    loss_kwargs = {k: getattr(cfg, k) for k in ('temperature', 'beta', 'gamma', 'delta', 'margin')}
    loss_kwargs.update(vcfg.get('loss', {}))
    if splits is None:
        splits = make_fold_splits(data.A, cfg.seed, cfg.n_folds, cfg.val_ratio, cfg.split_mode)
    n_folds = len(splits)
    A = data.A

    print(f'[{variant}] seed={cfg.seed}, {n_folds}-fold, '
          + ', '.join(f'{k}={v}' for k, v in cfg.hp().items()))
    t0 = datetime.now()
    folds = []
    for fold, split in enumerate(splits):
        if max_folds is not None and fold >= max_folds:
            break
        inp = build_fold_inputs(data, split['A_train'], K=cfg.K,
                                view_B=vcfg.get('view_B', 'gip'),
                                graph=vcfg.get('graph', 'hypergraph'),
                                rand_seed=cfg.seed + fold, view_b_graph=cfg.view_b_graph)
        members = []
        for e in range(cfg.n_ens):
            s_e = cfg.seed + fold + 1000 * e        # e = 0 is identical to a single model
            torch.manual_seed(s_e); np.random.seed(s_e); random.seed(s_e)
            model = build_model(data, inp, cfg, vcfg)
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
            members.append(train_one_fold(model, optimizer, data, inp, split, cfg, device=device,
                                          verbose=verbose and e == 0, loss_kwargs=loss_kwargs,
                                          no_dynamic=vcfg.get('no_dynamic', False)))
        best = members[0]
        if len(members) > 1:
            # Ensemble: each model selects its own epoch on validation, then the scores are averaged
            sc = np.mean([mb['scores'] for mb in members], axis=0)
            vm, tm = split['val_mask'], split['test_mask']
            best = dict(best, scores=sc, val_auc=roc_auc_score(A[vm], sc[vm]),
                        test_auc=roc_auc_score(A[tm], sc[tm]),
                        test_aupr=average_precision_score(A[tm], sc[tm]),
                        epoch=int(np.median([mb['epoch'] for mb in members])))
        if keep_preds:
            m = split['test_mask']
            best['y_true'], best['y_score'] = A[m], best['scores'][m]
        del best['scores']
        folds.append(best)

        jtxt = ''
        if best['jaccard']:
            last = best['jaccard'][-1]
            jtxt = f"  J_init(drug/dis)={last['drug_vs_init']:.3f}/{last['dis_vs_init']:.3f}"
        ttxt = f"test AUC={best['test_auc']:.4f} AUPR={best['test_aupr']:.4f} | " if show_test else ''
        print(f"  Fold {fold + 1}/{n_folds}: {ttxt}val AUC={best['val_auc']:.4f} "
              f"@ epoch {best['epoch']}{jtxt}")

    aucs = [f['test_auc'] for f in folds]
    auprs = [f['test_aupr'] for f in folds]
    vals = [f['val_auc'] for f in folds]
    res = dict(variant=variant, seed=cfg.seed, hp=cfg.hp(), split_mode=cfg.split_mode,
               val_auc_mean=float(np.mean(vals)), val_aucs=[float(v) for v in vals],
               auc_mean=float(np.mean(aucs)), auc_std=float(np.std(aucs)),
               aupr_mean=float(np.mean(auprs)), aupr_std=float(np.std(auprs)),
               fold_aucs=[float(v) for v in aucs], fold_auprs=[float(v) for v in auprs],
               best_epochs=[int(f['epoch']) for f in folds],
               jaccard=[f['jaccard'] for f in folds],
               elapsed=str(datetime.now() - t0))
    if keep_preds:
        res['fold_preds'] = [(f['y_true'], f['y_score']) for f in folds]
    if show_test:
        print(f"  => {variant}: val AUC={res['val_auc_mean']:.4f} | "
              f"test AUC={res['auc_mean']:.4f}+-{res['auc_std']:.4f}  "
              f"AUPR={res['aupr_mean']:.4f}+-{res['aupr_std']:.4f}  ({res['elapsed']})\n")
    else:
        print(f"  => {variant}: val AUC={res['val_auc_mean']:.4f}  ({res['elapsed']})\n")
    return res


def jaccard_table(res: dict) -> list:
    """Mean Jaccard over folds at every hypergraph rebuild."""
    by_epoch = {}
    for log in res['jaccard']:
        for r in log:
            by_epoch.setdefault(r['epoch'], []).append(r)
    rows = []
    for ep in sorted(by_epoch):
        rs = by_epoch[ep]
        rows.append(dict(epoch=ep, **{k: float(np.mean([r[k] for r in rs]))
                                      for k in ('drug_vs_init', 'dis_vs_init',
                                                'drug_vs_prev', 'dis_vs_prev')}))
    return rows


def save_json(obj, path: str):
    """Write results without the (large) per-fold predictions."""
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k != 'fold_preds'}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    with open(path, 'w') as f:
        json.dump(strip(obj), f, indent=2)
