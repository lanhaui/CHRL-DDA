"""Per-fold node features and propagation operators.

Everything that depends on associations is built from the training matrix of the
fold only; the similarity matrices S_drug and S_disease do not contain labels.
"""
import numpy as np
import torch

from .data import DDAData
from .hypergraph import (assoc_hypergraph, build_hypergraph_laplacian, compute_gip_kernel,
                         gcn_normalize_from_sim)


def build_fold_inputs(data: DDAData, A_train: np.ndarray, K: int,
                      view_B: str = 'gip', graph: str = 'hypergraph',
                      rand_seed: int = 0, view_b_graph: str = 'assoc') -> dict:
    """Features X and operators G of the four (entity x view) encoders.

    view_B      : 'gip'    (default) GIP profiles of A_train
                  'random' ablation 'View B = random' (symmetric Gaussian matrices)
                  'A'      ablation 'w/o DV' (View B receives the inputs of View A)
    graph       : 'hypergraph' (default) | 'gcn' (ablation 'w/o HGCN')
    view_b_graph: 'assoc'   association hypergraph [A_train | I] for View B
                  'knn_gip' K-NN hypergraph on the View B similarity
                  Only used when view_B == 'gip'; the ablation variants keep K-NN.
    """
    A_tr = torch.tensor(A_train, dtype=torch.float32)

    if view_B == 'gip':
        SB_d = compute_gip_kernel(A_train)
        SB_s = compute_gip_kernel(A_train.T)
    elif view_B == 'random':
        g = torch.Generator().manual_seed(rand_seed * 9973 + 1)
        R_d = torch.randn(data.n_drug, data.n_drug, generator=g)
        R_s = torch.randn(data.n_disease, data.n_disease, generator=g)
        SB_d = (0.5 * (R_d + R_d.T)).numpy()
        SB_s = (0.5 * (R_s + R_s.T)).numpy()
    elif view_B == 'A':
        SB_d, SB_s = data.S_drug, data.S_disease
    else:
        raise ValueError(view_B)

    X_dA = torch.cat([data.S_drug_t, A_tr], dim=1)
    X_disA = torch.cat([data.S_disease_t, A_tr.T], dim=1)
    X_dB = torch.cat([torch.tensor(SB_d, dtype=torch.float32), A_tr], dim=1)
    X_disB = torch.cat([torch.tensor(SB_s, dtype=torch.float32), A_tr.T], dim=1)

    if graph == 'gcn':
        G_dA = G_dB = gcn_normalize_from_sim(data.S_drug)
        G_disA = G_disB = gcn_normalize_from_sim(data.S_disease)
    elif graph == 'hypergraph':
        G_dA = build_hypergraph_laplacian(data.S_drug, K)
        G_disA = build_hypergraph_laplacian(data.S_disease, K)
        if view_B == 'gip' and view_b_graph == 'assoc':
            G_dB = assoc_hypergraph(A_train)
            G_disB = assoc_hypergraph(A_train.T)
        else:
            G_dB = build_hypergraph_laplacian(SB_d, K)
            G_disB = build_hypergraph_laplacian(SB_s, K)
    else:
        raise ValueError(graph)

    return dict(G_dA=G_dA, G_dB=G_dB, G_disA=G_disA, G_disB=G_disB,
                X_dA=X_dA, X_dB=X_dB, X_disA=X_disA, X_disB=X_disB)
