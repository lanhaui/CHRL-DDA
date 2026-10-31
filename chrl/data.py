"""Dataset loading."""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

# File names of each benchmark: (association matrix, drug similarity, disease similarity).
DATASET_FILES = {
    'Cdataset': ('DiDrA.csv',   'DrugSim.csv',   'DiseaseSim.csv'),
    'Ldataset': ('DiDrA_L.csv', 'DrugSim_L.csv', 'DiseaseSim_L.csv'),
    'Fdataset': ('DiDrA_F.csv', 'DrugSim_F.csv', 'DiseaseSim_F.csv'),
}


@dataclass
class DDAData:
    """Known associations and similarity matrices of one benchmark."""
    name: str
    A: np.ndarray            # (n_drug, n_disease) binary association matrix
    S_drug: np.ndarray       # (n_drug, n_drug) drug similarity
    S_disease: np.ndarray    # (n_disease, n_disease) disease similarity

    @property
    def n_drug(self) -> int:
        return self.A.shape[0]

    @property
    def n_disease(self) -> int:
        return self.A.shape[1]

    @property
    def S_drug_t(self) -> torch.Tensor:
        return torch.tensor(self.S_drug, dtype=torch.float32)

    @property
    def S_disease_t(self) -> torch.Tensor:
        return torch.tensor(self.S_disease, dtype=torch.float32)


def load_dataset(data_dir: str, name: str = 'Cdataset') -> DDAData:
    """Read the three CSV files of a benchmark from `data_dir`.

    The association file is stored as (disease x drug) and is transposed to
    A (drug x disease).
    """
    f_assoc, f_drug, f_dis = (os.path.join(data_dir, f) for f in DATASET_FILES[name])
    for path in (f_assoc, f_drug, f_dis):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    A = pd.read_csv(f_assoc, header=None).values.T.astype(np.float32)
    S_drug = pd.read_csv(f_drug, header=None).values.astype(np.float32)
    S_disease = pd.read_csv(f_dis, header=None).values.astype(np.float32)

    n_drug, n_disease = A.shape
    assert S_drug.shape == (n_drug, n_drug), f'S_drug has shape {S_drug.shape}'
    assert S_disease.shape == (n_disease, n_disease), f'S_disease has shape {S_disease.shape}'
    return DDAData(name, A, S_drug, S_disease)


def read_names(path: str) -> list:
    """Read one name per line (the name files of Cdataset are UTF-16 encoded)."""
    for enc in ('utf-16', 'utf-8'):
        try:
            with open(path, encoding=enc) as f:
                return [line.strip() for line in f]
        except UnicodeError:
            continue
    raise ValueError(f'Cannot decode {path}')


def get_device() -> torch.device:
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
