"""Similarity kernels and hypergraph construction."""
import numpy as np
import torch


def compute_gip_kernel(X: np.ndarray) -> np.ndarray:
    """Gaussian interaction profile kernel over the rows of X.

    Must only be called on the training associations of a fold.
    """
    norms_sq = np.sum(X ** 2, axis=1)
    gamma = 1.0 / (np.mean(norms_sq) + 1e-8)
    dist_sq = norms_sq[:, None] + norms_sq[None, :] - 2 * (X @ X.T)
    return np.exp(-gamma * dist_sq).astype(np.float32)


def knn_neighbors(S: np.ndarray, K: int) -> np.ndarray:
    """Indices (n, K) of the K most similar nodes of each node, excluding itself."""
    S_copy = np.array(S, copy=True)
    np.fill_diagonal(S_copy, -np.inf)
    return np.argsort(S_copy, axis=1)[:, -K:]


def incidence_from_neighbors(nb: np.ndarray) -> np.ndarray:
    """Incidence matrix H (n, n) whose column i is the hyperedge e_i = {i} U nb[i]."""
    n, K = nb.shape
    H = np.zeros((n, n), dtype=np.float32)
    H[nb.ravel(), np.repeat(np.arange(n), K)] = 1.0
    H[np.arange(n), np.arange(n)] = 1.0
    return H


def laplacian_from_incidence(H: np.ndarray) -> torch.Tensor:
    """Propagation operator Theta = D_v^{-1/2} H D_e^{-1} H^T D_v^{-1/2} (Zhou et al., 2006).

    H may have more columns than nodes (e.g. [H_S | H_learned]).
    """
    d_e = H.sum(axis=0)
    d_v = H.sum(axis=1)
    D_e_inv = np.diag(1.0 / (d_e + 1e-8))
    D_v_inv_sqrt = np.diag(1.0 / (np.sqrt(d_v) + 1e-8))
    G = D_v_inv_sqrt @ H @ D_e_inv @ H.T @ D_v_inv_sqrt
    return torch.tensor(G, dtype=torch.float32)


def laplacian_from_neighbors(nb: np.ndarray) -> torch.Tensor:
    return laplacian_from_incidence(incidence_from_neighbors(nb))


def build_hypergraph_laplacian(S: np.ndarray, K: int) -> torch.Tensor:
    """K-NN hypergraph operator built directly from a similarity matrix."""
    return laplacian_from_neighbors(knn_neighbors(S, K))


def assoc_hypergraph(A_tr: np.ndarray) -> torch.Tensor:
    """Association hypergraph for the row entities of A_tr.

    Every column of A_tr is a hyperedge (on the drug side, each disease connects all
    drugs associated with it in the training matrix), plus a singleton hyperedge {i}
    per node so that nodes without training associations keep their own features.
    """
    n = A_tr.shape[0]
    H = np.hstack([A_tr.astype(np.float32), np.eye(n, dtype=np.float32)])
    return laplacian_from_incidence(H)


def gcn_normalize_from_sim(S: np.ndarray) -> torch.Tensor:
    """Pairwise GCN operator D^{-1/2} (S + I) D^{-1/2}, used by the 'w/o HGCN' ablation."""
    n = S.shape[0]
    A_self = S.astype(np.float32) + np.eye(n, dtype=np.float32)
    deg = A_self.sum(axis=1)
    d_inv = np.zeros_like(deg)
    nz = deg > 0
    d_inv[nz] = np.power(deg[nz], -0.5)
    D_inv = np.diag(d_inv)
    return torch.tensor(D_inv @ A_self @ D_inv, dtype=torch.float32)


def row_minmax(S: np.ndarray) -> np.ndarray:
    """Row-wise min-max scaling that ignores the diagonal.

    The diagonal of S_hat (= ||z_i||^2) is much larger than the off-diagonal entries,
    so a global scaling would squash every off-diagonal value towards zero. The
    transform is monotone within each row and therefore keeps each row's K-NN ranking.
    """
    S = np.array(S, dtype=np.float64, copy=True)
    np.fill_diagonal(S, np.nan)
    lo = np.nanmin(S, axis=1, keepdims=True)
    hi = np.nanmax(S, axis=1, keepdims=True)
    S = (S - lo) / (hi - lo + 1e-12)
    np.fill_diagonal(S, 0.0)
    return S


def hyperedge_sets(nb: np.ndarray) -> list:
    return [set(row.tolist()) | {i} for i, row in enumerate(nb)]


def mean_jaccard(E1: list, E2: list) -> float:
    """Mean Jaccard overlap between corresponding hyperedges of two hypergraphs."""
    return float(np.mean([len(a & b) / len(a | b) for a, b in zip(E1, E2)]))
