"""CHRL-DDA network: dual-view HGCN encoders, adaptive fusion, similarity
reconstruction and association decoder."""
import math

import torch
import torch.nn as nn


class HGCNLayer(nn.Module):
    """Hypergraph convolution: LeakyReLU(LayerNorm(G @ W(Dropout(X))))."""
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.W = nn.Linear(in_dim, out_dim, bias=True)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, G, X):
        return self.act(self.norm(G @ self.W(self.drop(X))))


class HGCN(nn.Module):
    """Two-layer HGCN with a skip connection from the first layer's output."""
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.layer1 = HGCNLayer(in_dim, hid_dim, dropout)
        self.layer2 = HGCNLayer(hid_dim, out_dim, dropout)
        self.proj_skip = nn.Linear(hid_dim, out_dim, bias=False)

    def forward(self, G, X):
        h1 = self.layer1(G, X)
        h2 = self.layer2(G, h1)
        return h2 + self.proj_skip(h1)


class ProjectionHead(nn.Module):
    """Two-layer MLP used before the intra-modal contrastive loss."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, in_dim), nn.ReLU(), nn.Linear(in_dim, out_dim))

    def forward(self, x):
        return self.net(x)


class AdaptiveFusion(nn.Module):
    """Per-node attention fusion: z_i = a_i z_i^A + (1 - a_i) z_i^B."""
    def __init__(self, dim: int):
        super().__init__()
        hid = max(dim // 4, 8)
        self.attn1 = nn.Sequential(nn.Linear(dim, hid), nn.ReLU(), nn.Linear(hid, 1))
        self.attn2 = nn.Sequential(nn.Linear(dim, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, Z1, Z2):
        alphas = torch.softmax(torch.cat([self.attn1(Z1), self.attn2(Z2)], dim=1), dim=1)
        return alphas[:, 0:1] * Z1 + alphas[:, 1:2] * Z2


class SimilarityReconstructor(nn.Module):
    """Z_proj = W2 ReLU(W1 Z) ; S_hat = Z_proj Z_proj^T."""
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, Z):
        Z_proj = self.proj(Z)
        return Z_proj @ Z_proj.T, Z_proj


class PairMLPDecoder(nn.Module):
    """logit_ij = w2^T Dropout(ReLU(W1 [z_i || z_j || z_i * z_j] + b1)) + b2 for all pairs.

    W1 is split into three blocks so that the concatenated pair vectors are never
    materialized.
    """
    def __init__(self, dim: int, hid: int = 128, dropout: float = 0.2):
        super().__init__()
        self.Wd = nn.Linear(dim, hid, bias=True)
        self.Ws = nn.Linear(dim, hid, bias=False)
        self.Wp = nn.Parameter(torch.empty(dim, hid))
        nn.init.xavier_uniform_(self.Wp)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hid, 1)

    def forward(self, Zd, Zs):
        pair = torch.einsum('ik,jk,kh->ijh', Zd, Zs, self.Wp)          # (N_d, N_s, hid)
        h = torch.relu(self.Wd(Zd)[:, None, :] + self.Ws(Zs)[None, :, :] + pair)
        return self.out(self.drop(h)).squeeze(-1)                        # (N_d, N_s)


class CHRL_DDA(nn.Module):
    def __init__(self, n_drug, n_disease, in_dim_drug, in_dim_dis,
                 hid_dim=256, emb_dim=128, dropout=0.0, decoder='mlp'):
        super().__init__()
        self.decoder = decoder
        if decoder == 'bilinear':
            self.W_dec = nn.Parameter(torch.eye(emb_dim))      # initialized to I, i.e. starts as 'dot'
        elif decoder == 'mlp':
            self.mlp_dec = PairMLPDecoder(emb_dim)
        elif decoder != 'dot':
            raise ValueError(decoder)
        self.n_drug = n_drug
        self.n_disease = n_disease
        self.hgcn_drug_A = HGCN(in_dim_drug, hid_dim, emb_dim, dropout)
        self.hgcn_drug_B = HGCN(in_dim_drug, hid_dim, emb_dim, dropout)
        self.hgcn_disease_A = HGCN(in_dim_dis, hid_dim, emb_dim, dropout)
        self.hgcn_disease_B = HGCN(in_dim_dis, hid_dim, emb_dim, dropout)
        self.proj_drug = ProjectionHead(emb_dim, emb_dim)
        self.proj_disease = ProjectionHead(emb_dim, emb_dim)
        self.fusion_drug = AdaptiveFusion(emb_dim)
        self.fusion_disease = AdaptiveFusion(emb_dim)
        self.recon_drug = SimilarityReconstructor(emb_dim)
        self.recon_disease = SimilarityReconstructor(emb_dim)

    def forward(self, G_dA, G_dB, G_disA, G_disB, X_dA, X_dB, X_disA, X_disB):
        Z_d1 = self.hgcn_drug_A(G_dA, X_dA)
        Z_d2 = self.hgcn_drug_B(G_dB, X_dB)
        Z_dis1 = self.hgcn_disease_A(G_disA, X_disA)
        Z_dis2 = self.hgcn_disease_B(G_disB, X_disB)

        u_d1, u_d2 = self.proj_drug(Z_d1), self.proj_drug(Z_d2)
        u_dis1, u_dis2 = self.proj_disease(Z_dis1), self.proj_disease(Z_dis2)

        Z_M = self.fusion_drug(Z_d1, Z_d2)
        Z_D = self.fusion_disease(Z_dis1, Z_dis2)

        S_hat_drug, _ = self.recon_drug(Z_M)
        S_hat_disease, _ = self.recon_disease(Z_D)

        if self.decoder == 'dot':
            ReG = Z_M @ Z_D.T
            score = torch.sigmoid(ReG / math.sqrt(self.n_disease))
        elif self.decoder == 'bilinear':
            ReG = Z_M @ self.W_dec @ Z_D.T
            score = torch.sigmoid(ReG / math.sqrt(self.n_disease))
        else:
            ReG = self.mlp_dec(Z_M, Z_D)
            score = torch.sigmoid(ReG)

        return {'Z_M': Z_M, 'Z_D': Z_D,
                'u_d1': u_d1, 'u_d2': u_d2, 'u_dis1': u_dis1, 'u_dis2': u_dis2,
                'S_hat_drug': S_hat_drug, 'S_hat_disease': S_hat_disease,
                'ReG': ReG, 'score': score}


# ---------------------------------------------------------------------------
# Modules used by the ablation variants
# ---------------------------------------------------------------------------
class MeanFusion(nn.Module):
    """w/o AVF: Z = 0.5 (Z1 + Z2)."""
    def forward(self, Z1, Z2):
        return 0.5 * (Z1 + Z2)


class FirstViewOnly(nn.Module):
    """Single view: Z = Z1. The View B encoders still run but receive no gradient
    (gamma = 0 and Z2 is unused)."""
    def forward(self, Z1, Z2):
        return Z1


class HGCNLayer_NoLN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=True)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, G, X):
        return self.act(G @ self.W(X))


class HGCN_NoSkipLN(nn.Module):
    """w/o skip+LN: two-layer HGCN without skip connection and without LayerNorm."""
    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
        self.layer1 = HGCNLayer_NoLN(in_dim, hid_dim)
        self.layer2 = HGCNLayer_NoLN(hid_dim, out_dim)

    def forward(self, G, X):
        return self.layer2(G, self.layer1(G, X))
