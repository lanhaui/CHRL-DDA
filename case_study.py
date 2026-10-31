"""Case study: train CHRL-DDA on all known associations and rank unobserved drugs
for selected diseases.

This is prediction of new associations, not evaluation, so no data are held out.
Without a validation subset the number of epochs is fixed (default: 440, the median
best epoch of the ten cross-validation folds).

Example (Cdataset: 24 = breast cancer, 189 = lung cancer):
    python case_study.py --data-dir data --diseases 189 24 \
        --drug-dict data/drug_dict.csv --disease-dict data/disease_dict.csv
"""
import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn

from chrl import Config, get_device, load_dataset
from chrl.cv import build_model
from chrl.features import build_fold_inputs
from chrl.losses import compute_total_loss
from chrl.train import dynamic_update_hypergraph


def load_dict(path: str, id_col: str) -> dict:
    """Map row index -> (identifier, name) from a CSV with columns ID, <id_col>, Name."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as f:
        return {int(r['ID']): (r[id_col], r['Name']) for r in csv.DictReader(f)}


def train_final_model(data, cfg: Config, epochs: int, seed: int, device) -> np.ndarray:
    """Train one model on the full association matrix and return its score matrix."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    A = data.A
    rng = np.random.RandomState(seed)
    U_all = A == 0
    pos = np.argwhere(A == 1)
    u_idx = np.argwhere(U_all)
    neg = u_idx[rng.choice(len(u_idx), size=len(pos), replace=False)]
    train_mask = np.zeros_like(U_all)
    train_mask[pos[:, 0], pos[:, 1]] = True
    train_mask[neg[:, 0], neg[:, 1]] = True

    inp = build_fold_inputs(data, A, K=cfg.K, view_b_graph=cfg.view_b_graph)
    model = build_model(data, inp, cfg, {}).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg.eta_min)

    G = {k: inp[k].to(device) for k in ('G_dA', 'G_dB', 'G_disA', 'G_disB')}
    X = {k: inp[k].to(device) for k in ('X_dA', 'X_dB', 'X_disA', 'X_disB')}
    A_t = torch.tensor(A, dtype=torch.float32, device=device)
    mask_t = torch.tensor(train_mask, dtype=torch.bool, device=device)
    U_t = torch.tensor(U_all, dtype=torch.bool, device=device)
    S_d, S_s = data.S_drug_t.to(device), data.S_disease_t.to(device)
    pos_t = A_t.bool()
    u_flat = U_t.flatten().nonzero().squeeze(1)

    def forward():
        return model(G['G_dA'], G['G_dB'], G['G_disA'], G['G_disB'],
                     X['X_dA'], X['X_dB'], X['X_disA'], X['X_disB'])

    for ep in range(1, epochs + 1):
        if cfg.resample_neg:
            m = pos_t.clone().flatten()
            m[u_flat[torch.randperm(len(u_flat), device=device)[:len(pos)]]] = True
            mask_t = m.view_as(pos_t)
        model.train(); opt.zero_grad()
        out = forward()
        loss = compute_total_loss(out, A_t, S_d, S_s, mask_t, U_t, temperature=cfg.temperature,
                                  beta=cfg.beta, gamma=cfg.gamma, delta=cfg.delta, margin=cfg.margin)
        loss['L'].backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step(); sch.step()
        if ep >= cfg.dyn_start and ep % cfg.dyn_every == 0:
            G['G_dA'], G['G_disA'], _, _ = dynamic_update_hypergraph(
                out, data, K=cfg.K, device=device, alpha=cfg.dyn_alpha,
                source=cfg.du_source, mode=cfg.du_mode)
        if ep % 100 == 0:
            print(f'  Epoch {ep}/{epochs}  L={loss["L"].item():.4f}')

    model.eval()
    with torch.no_grad():
        return forward()['score'].cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--dataset', default='Cdataset')
    ap.add_argument('--config', default=None)
    ap.add_argument('--name', default='best')
    ap.add_argument('--diseases', type=int, nargs='+', required=True, help='disease column indices')
    ap.add_argument('--epochs', type=int, default=440)
    ap.add_argument('--n-models', type=int, default=1, help='models with different seeds whose scores are averaged')
    ap.add_argument('--top', type=int, default=15)
    ap.add_argument('--drug-dict', default=None, help='CSV with columns ID, DrugBank_ID, Name')
    ap.add_argument('--disease-dict', default=None, help='CSV with columns ID, OMIM_ID, Name')
    ap.add_argument('--out-dir', default='results')
    args = ap.parse_args()

    data = load_dataset(args.data_dir, args.dataset)
    cfg = Config.from_json(args.config, args.name) if args.config else Config()
    device = get_device()
    drugs = load_dict(args.drug_dict, 'DrugBank_ID')
    diseases = load_dict(args.disease_dict, 'OMIM_ID')

    scores = np.mean([train_final_model(data, cfg, args.epochs, cfg.seed + 1000 * e, device)
                      for e in range(args.n_models)], axis=0)
    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, f'final_scores_{args.dataset}.npy'), scores)

    for j in args.diseases:
        col = scores[:, j].copy()
        known = data.A[:, j] == 1
        col[known] = -1.0                     # rank only unobserved pairs
        print(f'\nDisease [{j}] {" ".join(diseases.get(j, ("", "")))}  '
              f'(known associations excluded: {int(known.sum())})')
        print(f"{'Rank':<6}{'Index':<8}{'DrugBank ID':<14}{'Drug':<32}{'Score'}")
        for rank, d in enumerate(np.argsort(col)[::-1][:args.top], 1):
            db, name = drugs.get(d, ('', ''))
            print(f'{rank:<6}{d:<8}{db:<14}{name:<32}{col[d]:.6f}')


if __name__ == '__main__':
    main()
