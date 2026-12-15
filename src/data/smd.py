"""Loading and hygiene for the Server Machine Dataset (SMD).

SMD layout (per machine <name>):
  <root>/train/<name>.txt       comma-separated floats, no header  (normal)
  <root>/test/<name>.txt        comma-separated floats, no header
  <root>/test_label/<name>.txt  one 0/1 per line, aligned to test rows
"""
from __future__ import annotations
import os
from dataclasses import dataclass
import numpy as np


@dataclass
class Machine:
    name: str
    train: np.ndarray           # (T_train, D) raw
    test: np.ndarray            # (T_test, D) raw
    labels: np.ndarray          # (T_test,) in {0,1}


def list_machines(root: str) -> list[str]:
    tdir = os.path.join(root, "train")
    names = [f[:-4] for f in os.listdir(tdir) if f.endswith(".txt")]
    return sorted(names)


def load_machine(root: str, name: str) -> Machine:
    train = np.loadtxt(os.path.join(root, "train", name + ".txt"), delimiter=",")
    test = np.loadtxt(os.path.join(root, "test", name + ".txt"), delimiter=",")
    labels = np.loadtxt(os.path.join(root, "test_label", name + ".txt"), delimiter=",")
    train = np.atleast_2d(train)
    test = np.atleast_2d(test)
    labels = labels.astype(int).ravel()
    return Machine(name=name, train=train, test=test, labels=labels)


def hygiene_fit(train: np.ndarray):
    """Fit hygiene strictly on TRAIN: locate finite-filling and non-constant columns.

    Returns a dict of fitted parameters applied later to any split.
    """
    col_median = np.nanmedian(np.where(np.isfinite(train), train, np.nan), axis=0)
    col_median = np.where(np.isfinite(col_median), col_median, 0.0)
    std = np.nanstd(train, axis=0)
    keep = std > 1e-8                       # drop constant/duplicate-flat columns
    if not keep.any():
        keep = np.ones(train.shape[1], dtype=bool)
    return {"col_median": col_median, "keep": keep}


def hygiene_apply(X: np.ndarray, params: dict) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    med = params["col_median"]
    bad = ~np.isfinite(X)
    if bad.any():
        X = X.copy()
        X[bad] = np.take(med, np.where(bad)[1])
    return X[:, params["keep"]]


def time_aware_val_split(train: np.ndarray, val_frac: float):
    """Carve a validation tail from the END of the training series (no leakage)."""
    n = train.shape[0]
    cut = int(round(n * (1.0 - val_frac)))
    cut = max(1, min(cut, n - 1))
    return train[:cut], train[cut:]
