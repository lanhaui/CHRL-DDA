"""Experiment configuration.

`Config` holds every setting used by the pipeline. The defaults are the final
configuration reported in the paper (entry 'best' of configs/cdataset_configs.json).
The tunable fields (returned by `Config.hp()`) use the same keys as the JSON result
files, so any named configuration can be loaded with `Config.from_json(path, name)`.
"""
import json
from dataclasses import dataclass, asdict, fields, replace

# Keys that are searched / reported as hyperparameters.
HP_KEYS = ('K', 'emb_dim', 'lr', 'wd', 'temperature', 'beta', 'gamma', 'delta',
           'margin', 'dropout', 'dyn_start', 'dyn_alpha', 'resample_neg',
           'du_source', 'du_mode', 'n_ens', 'view_b_graph', 'decoder')


@dataclass(frozen=True)
class Config:
    # --- protocol ---------------------------------------------------------
    seed: int = 42
    n_folds: int = 10
    val_ratio: float = 0.1          # fraction of training positives held out for validation (81/9/10)
    split_mode: str = 'shared'      # 'shared': test folds identical to the re-evaluated baselines
    # --- optimization (fixed) --------------------------------------------
    n_epoch: int = 800
    eta_min: float = 1e-5           # final learning rate of the cosine schedule
    patience: int = 80              # early stopping, counted in evaluations (every `eval_every` epochs)
    eval_every: int = 10
    dyn_every: int = 20             # interval T_u between dynamic hypergraph updates
    hid_dim: int = 256              # width h_1 of the first HGCN layer
    # --- hyperparameters (see HP_KEYS) -----------------------------------
    K: int = 5                      # neighbors per K-NN hyperedge (View A)
    emb_dim: int = 128              # embedding dimension h
    lr: float = 5e-4
    wd: float = 1e-4
    temperature: float = 0.2        # tau, shared by both contrastive losses
    beta: float = 1.0               # lambda_recon
    gamma: float = 0.1              # lambda_intra
    delta: float = 1.0              # lambda_inter
    margin: float = 0.2             # m in the cross-modal margin term
    dropout: float = 0.4            # dropout on the input of each HGCN layer
    dyn_start: int = 100            # warm-up T_0 before the first dynamic update
    dyn_alpha: float = 0.5          # alpha in S_mix = alpha*R(S) + (1-alpha)*R(S_hat)
    resample_neg: bool = True       # redraw the 1:1 BCE negatives from U at every epoch
    du_source: str = 'shat'         # 'shat': reconstructed similarity S_hat ; 'emb': cosine of fused embeddings
    du_mode: str = 'mix'            # 'mix': K-NN on S_mix ; 'augment': keep S hyperedges and append learned ones
    n_ens: int = 3                  # models per fold whose scores are averaged
    view_b_graph: str = 'assoc'     # 'assoc': association hypergraph from A_train ; 'knn_gip': K-NN on GIP
    decoder: str = 'mlp'            # 'mlp' | 'dot' | 'bilinear'

    def hp(self) -> dict:
        """Tunable hyperparameters as a plain dict (same keys as the result files)."""
        return {k: getattr(self, k) for k in HP_KEYS}

    def with_hp(self, **overrides) -> 'Config':
        unknown = set(overrides) - {f.name for f in fields(self)}
        if unknown:
            raise KeyError(f'Unknown setting(s): {sorted(unknown)}')
        return replace(self, **overrides)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str, name: str = None) -> 'Config':
        """Load a configuration file.

        The file may contain a single dict of settings, or a dict of named
        configurations (as written by `tune.py`), in which case `name` selects one.
        """
        with open(path) as f:
            obj = json.load(f)
        if name is not None:
            obj = obj[name]
        known = {f.name for f in fields(cls)}
        return cls().with_hp(**{k: v for k, v in obj.items() if k in known})
