"""Dataset loading and train/val/test splitting.

Two real tabular binary-classification datasets, both fetched from OpenML:

* MAGIC Gamma Telescope (OpenML id 1120; UCI id 159): 19,020 samples, 10 continuous features.
* Musk v2               (OpenML id 1116; UCI id 75):   6,598 samples, 166 integer features.

Musk v2 contains many conformations of the same molecule. A random split would put
conformations of one molecule on both sides of the split (leakage), so Musk is split
by molecule (group-wise); MAGIC is split with plain stratification.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


@dataclass
class Dataset:
    name: str
    X: np.ndarray            # (n, d) float64
    y: np.ndarray            # (n,) int {0, 1}
    feature_names: list
    groups: np.ndarray       # (n,) group id per sample, or None
    source: str


def load_magic() -> Dataset:
    b = fetch_openml(data_id=1120, as_frame=True)
    X = b.data.to_numpy(dtype=float)
    names = [c.rstrip(":") for c in b.data.columns]
    y = (b.target.astype(str).to_numpy() == "g").astype(int)   # 1 = gamma (signal)
    return Dataset("magic", X, y, names, None,
                   "OpenML 1120 / UCI MAGIC Gamma Telescope, doi:10.24432/C52C8B")


def load_musk() -> Dataset:
    b = fetch_openml(data_id=1116, as_frame=True)
    df = b.data
    groups = df["molecule_name"].astype(str).to_numpy()
    feats = df.drop(columns=["molecule_name"])
    X = feats.to_numpy(dtype=float)
    y = (b.target.astype(str).to_numpy() == "1").astype(int)   # 1 = musk
    return Dataset("musk", X, y, list(feats.columns), groups,
                   "OpenML 1116 / UCI Musk (Version 2), doi:10.24432/C51608")


LOADERS = {"magic": load_magic, "musk": load_musk}


def split_indices(ds: Dataset, seed: int = 0):
    """60/20/20 train/val/test split (5 folds: 3 train, 1 val, 1 test).

    Stratified on the label; group-aware when the dataset has groups.
    """
    if ds.groups is None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = [te for _, te in cv.split(ds.X, ds.y)]
    else:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = [te for _, te in cv.split(ds.X, ds.y, ds.groups)]
    test, val = folds[0], folds[1]
    train = np.concatenate(folds[2:])
    return np.sort(train), np.sort(val), np.sort(test)
