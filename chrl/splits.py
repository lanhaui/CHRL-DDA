"""Leakage-free cross-validation splits.

Each fold provides
  A_train    : training associations (the only association matrix the model sees),
  U          : unobserved pairs usable during training (A_train == 0, excluding all
               validation and test pairs),
  train_mask : training positives + an equal number of negatives drawn from U,
  val_mask   : validation positives + negatives (used only for model selection),
  test_mask  : test positives + negatives (used only for reporting).
"""
import random

import numpy as np
from sklearn.model_selection import KFold


def to_mask(pairs: np.ndarray, shape: tuple) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    m[pairs[:, 0], pairs[:, 1]] = True
    return m


def _finish_split(A, rng, train_pos, val_pos, test_pos, val_neg, test_neg) -> dict:
    shape = A.shape
    A_train = np.zeros(shape, dtype=np.float32)
    A_train[train_pos[:, 0], train_pos[:, 1]] = 1.0

    val_mask = to_mask(np.vstack([val_pos, val_neg]), shape)
    test_mask = to_mask(np.vstack([test_pos, test_neg]), shape)
    heldout = val_mask | test_mask

    U = (A_train == 0) & ~heldout
    u_idx = np.argwhere(U)
    train_neg = u_idx[rng.choice(len(u_idx), size=len(train_pos), replace=False)]
    train_mask = to_mask(np.vstack([train_pos, train_neg]), shape)

    # Leakage checks
    assert not (U & (A == 1)).any()
    assert not (train_mask & heldout).any()
    assert not (val_mask & test_mask).any()
    assert A_train[heldout].sum() == 0
    return dict(A_train=A_train, U=U, train_mask=train_mask,
                val_mask=val_mask, test_mask=test_mask)


def make_fold_splits_shared(A: np.ndarray, seed: int = 42, n_folds: int = 10,
                            val_ratio: float = 0.1) -> list:
    """Splits whose test folds are identical to the shared protocol used to
    re-evaluate the baselines (KFold over shuffled positive pairs, 1:1 negatives drawn
    from the global NumPy stream). A validation subset is then carved out of each
    training part with a separate RNG, so the shared random stream is not disturbed.
    """
    np.random.seed(seed)
    random.seed(seed)
    pos_rows, pos_cols = np.where(A == 1)
    pos_pairs = list(zip(pos_rows.tolist(), pos_cols.tolist()))
    random.shuffle(pos_pairs)
    neg_rows, neg_cols = np.where(A == 0)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    raw = []
    for tr_idx, te_idx in kf.split(pos_pairs):
        train_pos = np.array([pos_pairs[i] for i in tr_idx])
        test_pos = np.array([pos_pairs[i] for i in te_idx])
        # The shared protocol draws train + test negatives in one call; only the
        # test part is used here, but the draw size must match to keep the stream aligned.
        n_need = len(train_pos) + len(test_pos)
        sel = np.random.choice(len(neg_rows), size=n_need, replace=False)
        test_sel = sel[len(train_pos):]
        test_neg = np.stack([neg_rows[test_sel], neg_cols[test_sel]], axis=1)
        raw.append((train_pos, test_pos, test_neg))

    splits = []
    for fold, (train_pos, test_pos, test_neg) in enumerate(raw):
        rng = np.random.RandomState(seed * 1000 + fold)
        perm = rng.permutation(len(train_pos))
        n_val = int(round(val_ratio * len(train_pos)))
        val_pos, train_pos = train_pos[perm[:n_val]], train_pos[perm[n_val:]]
        cand = np.argwhere((A == 0) & ~to_mask(test_neg, A.shape))
        val_neg = cand[rng.choice(len(cand), size=len(val_pos), replace=False)]
        splits.append(_finish_split(A, rng, train_pos, val_pos, test_pos, val_neg, test_neg))
    return splits


def make_fold_splits(A: np.ndarray, seed: int = 42, n_folds: int = 10,
                     val_ratio: float = 0.1, mode: str = 'shared') -> list:
    if mode == 'shared':
        return make_fold_splits_shared(A, seed, n_folds, val_ratio)
    raise ValueError(mode)
