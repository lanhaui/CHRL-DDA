"""Training objective L = L_pred + beta L_recon + gamma L_intra + delta L_inter."""
import torch
import torch.nn.functional as F


def intra_contrastive_loss(u, v, temperature: float = 0.5):
    """Symmetric NT-Xent over 2n samples; the positive of u_i is v_i."""
    n = u.shape[0]
    z = torch.cat([F.normalize(u, dim=1), F.normalize(v, dim=1)], dim=0)
    sim = z @ z.T / temperature
    sim = sim.masked_fill(torch.eye(2 * n, device=u.device, dtype=torch.bool), float('-inf'))
    labels = torch.arange(n, device=u.device)
    labels = torch.cat([labels + n, labels])
    return F.cross_entropy(sim, labels)


def cross_modal_loss(Z_M, Z_D, A_pos, neg_mask,
                     temperature: float = 0.5, margin: float = 0.5, lam: float = 0.5):
    """Multi-positive InfoNCE + margin term, row by row.

    For row i:  P_i = {k : A_pos[i, k] = 1}  (training positives)
                N_i = {k : neg_mask[i, k]}   (U, which excludes every validation/test pair)
    Only P_i U N_i enters the denominator, so held-out pairs never contribute.
    """
    S = F.normalize(Z_M, dim=1) @ F.normalize(Z_D, dim=1).T / temperature

    pos_mask = (A_pos == 1).float()
    neg_mask = neg_mask.float()
    n_pos = pos_mask.sum(dim=1).clamp(min=1)
    n_neg = neg_mask.sum(dim=1).clamp(min=1)

    # -1e4 instead of -inf avoids NaN gradients
    valid = (pos_mask + neg_mask) > 0
    log_Z = torch.logsumexp(S.masked_fill(~valid, -1e4), dim=1)
    sum_pos = (S * pos_mask).sum(dim=1)
    nce_per_row = -(sum_pos / n_pos - log_Z)

    has_pos = pos_mask.sum(dim=1) > 0
    L_nce = nce_per_row[has_pos].mean()

    pos_mean = sum_pos / n_pos
    neg_mean = (S * neg_mask).sum(dim=1) / n_neg
    L_margin = torch.clamp(margin - (pos_mean - neg_mean), min=0.0)[has_pos].mean()

    return L_nce + lam * L_margin


def compute_total_loss(out, A_train_t, S_drug, S_disease, train_mask, neg_mask,
                       temperature=0.2, beta=1.0, gamma=0.1, delta=1.0, margin=0.2):
    L_pred = F.binary_cross_entropy(out['score'][train_mask], A_train_t[train_mask])

    L_recon = (F.mse_loss(out['S_hat_drug'], S_drug)
               + F.mse_loss(out['S_hat_disease'], S_disease))

    L_intra = (intra_contrastive_loss(out['u_d1'], out['u_d2'], temperature)
               + intra_contrastive_loss(out['u_dis1'], out['u_dis2'], temperature))

    L_inter = 0.5 * (
        cross_modal_loss(out['Z_M'], out['Z_D'], A_train_t, neg_mask,
                         temperature=temperature, margin=margin)
        + cross_modal_loss(out['Z_D'], out['Z_M'], A_train_t.T, neg_mask.T,
                           temperature=temperature, margin=margin)
    )

    L = L_pred + beta * L_recon + gamma * L_intra + delta * L_inter
    return {'L': L, 'L_pred': L_pred, 'L_recon': L_recon,
            'L_intra': L_intra, 'L_inter': L_inter}
