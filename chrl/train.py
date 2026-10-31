"""Dynamic hypergraph update and training of one model on one fold."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import Config
from .data import DDAData
from .hypergraph import (hyperedge_sets, incidence_from_neighbors, knn_neighbors,
                         laplacian_from_incidence, laplacian_from_neighbors, mean_jaccard,
                         row_minmax)
from .losses import compute_total_loss


def learned_similarity(out, source='shat'):
    """'shat': reconstructed similarities S_hat ; 'emb': cosine similarity of the fused embeddings."""
    with torch.no_grad():
        if source == 'shat':
            L_d, L_dis = out['S_hat_drug'], out['S_hat_disease']
        elif source == 'emb':
            Zm = F.normalize(out['Z_M'], dim=1)
            Zd = F.normalize(out['Z_D'], dim=1)
            L_d, L_dis = Zm @ Zm.T, Zd @ Zd.T
        else:
            raise ValueError(source)
        return L_d.detach().cpu().numpy(), L_dis.detach().cpu().numpy()


def dynamic_update_hypergraph(out, data: DDAData, K=5, device='cpu', alpha=0.5,
                              source='shat', mode='mix'):
    """Rebuild the View A operators.

    mode='mix'    : hyperedges = K-NN on S_mix = alpha*R(S) + (1-alpha)*R(S_learned),
                    with R the row-wise min-max scaling (alpha = 1 keeps the initial hypergraph).
    mode='augment': H = [H_S | H_learned], keeping the similarity hyperedges and appending
                    K-NN hyperedges of S_learned.
    Returns the new operators and the neighbor sets of the learned hyperedges (for Jaccard).
    """
    L_d, L_dis = learned_similarity(out, source)
    if mode == 'mix':
        nb_d = knn_neighbors(alpha * row_minmax(data.S_drug) + (1 - alpha) * row_minmax(L_d), K)
        nb_dis = knn_neighbors(alpha * row_minmax(data.S_disease) + (1 - alpha) * row_minmax(L_dis), K)
        G_d, G_dis = laplacian_from_neighbors(nb_d), laplacian_from_neighbors(nb_dis)
    elif mode == 'augment':
        nb_d, nb_dis = knn_neighbors(L_d, K), knn_neighbors(L_dis, K)
        G_d = laplacian_from_incidence(np.hstack([
            incidence_from_neighbors(knn_neighbors(data.S_drug, K)), incidence_from_neighbors(nb_d)]))
        G_dis = laplacian_from_incidence(np.hstack([
            incidence_from_neighbors(knn_neighbors(data.S_disease, K)), incidence_from_neighbors(nb_dis)]))
    else:
        raise ValueError(mode)
    return G_d.to(device), G_dis.to(device), nb_d, nb_dis


def train_one_fold(model, optimizer, data: DDAData, inp: dict, split: dict, cfg: Config,
                   device='cpu', verbose=False, loss_kwargs=None, no_dynamic=False):
    """Train one model and return the checkpoint with the best validation AUC.

    The returned dict holds the full score matrix of that checkpoint, its validation
    and test metrics, the selected epoch, and the Jaccard log of the dynamic updates.
    """
    A = data.A
    G = {k: inp[k].to(device) for k in ('G_dA', 'G_dB', 'G_disA', 'G_disB')}
    X = {k: inp[k].to(device) for k in ('X_dA', 'X_dB', 'X_disA', 'X_disB')}
    A_train_t = torch.tensor(split['A_train'], dtype=torch.float32, device=device)
    train_mask_t = torch.tensor(split['train_mask'], dtype=torch.bool, device=device)
    neg_mask_t = torch.tensor(split['U'], dtype=torch.bool, device=device)
    S_d, S_s = data.S_drug_t.to(device), data.S_disease_t.to(device)
    val_mask, test_mask = split['val_mask'], split['test_mask']
    model = model.to(device)

    def forward():
        return model(G['G_dA'], G['G_dB'], G['G_disA'], G['G_disB'],
                     X['X_dA'], X['X_dB'], X['X_disA'], X['X_disB'])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.n_epoch,
                                                           eta_min=cfg.eta_min)

    K = cfg.K
    E0_d = hyperedge_sets(knn_neighbors(data.S_drug, K))
    E0_dis = hyperedge_sets(knn_neighbors(data.S_disease, K))
    E_prev_d, E_prev_dis = E0_d, E0_dis
    jaccard_log = []

    best = dict(val_auc=-1.0, epoch=0)
    no_improve = 0

    if cfg.resample_neg:
        pos_mask_t = A_train_t.bool()
        n_pos = int(pos_mask_t.sum())
        u_flat = neg_mask_t.flatten().nonzero().squeeze(1)

    for epoch in range(1, cfg.n_epoch + 1):
        if cfg.resample_neg:
            pick = u_flat[torch.randperm(len(u_flat), device=device)[:n_pos]]
            train_mask_t = pos_mask_t.clone().flatten()
            train_mask_t[pick] = True
            train_mask_t = train_mask_t.view_as(pos_mask_t)

        model.train()
        optimizer.zero_grad()
        out = forward()
        losses = compute_total_loss(out, A_train_t, S_d, S_s, train_mask_t, neg_mask_t,
                                    **(loss_kwargs or {}))
        losses['L'].backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if (not no_dynamic) and epoch >= cfg.dyn_start and epoch % cfg.dyn_every == 0:
            G['G_dA'], G['G_disA'], nb_d, nb_dis = dynamic_update_hypergraph(
                out, data, K=K, device=device, alpha=cfg.dyn_alpha,
                source=cfg.du_source, mode=cfg.du_mode)
            E_d, E_dis = hyperedge_sets(nb_d), hyperedge_sets(nb_dis)
            jaccard_log.append(dict(
                epoch=epoch,
                drug_vs_init=mean_jaccard(E_d, E0_d),
                dis_vs_init=mean_jaccard(E_dis, E0_dis),
                drug_vs_prev=mean_jaccard(E_d, E_prev_d),
                dis_vs_prev=mean_jaccard(E_dis, E_prev_dis)))
            E_prev_d, E_prev_dis = E_d, E_dis

        if epoch % cfg.eval_every == 0 or epoch == cfg.n_epoch:
            model.eval()
            with torch.no_grad():
                scores = forward()['score'].cpu().numpy()
            val_auc = roc_auc_score(A[val_mask], scores[val_mask])

            if val_auc > best['val_auc']:
                best = dict(val_auc=val_auc, epoch=epoch,
                            test_auc=roc_auc_score(A[test_mask], scores[test_mask]),
                            test_aupr=average_precision_score(A[test_mask], scores[test_mask]),
                            scores=scores.copy())
                no_improve = 0
            else:
                no_improve += 1

            if verbose and epoch % 50 == 0:
                print(f'  Epoch {epoch:3d} | L={losses["L"].item():.4f} '
                      f'pred={losses["L_pred"].item():.3f} recon={losses["L_recon"].item():.3f} '
                      f'intra={losses["L_intra"].item():.3f} inter={losses["L_inter"].item():.3f} '
                      f'| val AUC={val_auc:.4f}')

            if no_improve >= cfg.patience:
                if verbose:
                    print(f'  [Early stop] epoch {epoch}, best val AUC={best["val_auc"]:.4f} @ {best["epoch"]}')
                break

    best['jaccard'] = jaccard_log
    return best
