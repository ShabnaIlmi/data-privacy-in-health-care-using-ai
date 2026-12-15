"""Downstream (analysis) utility of an anonymized release.

The paper measures utility with information-loss metrics only. To compare ARX with the
group's other methods, we also train the same model the Pfohl reproduction uses as its
"central" baseline (logistic regression on the same features and the same
train/val/test split) on the anonymized release, and report the group's metrics.

Scenario: the data holder releases the anonymized table; an analyst fits a model on it.
Suppressed records keep "*" in every QI and stay in the release (ARX output keeps them).

Model: L2 logistic regression, C chosen on pooled validation AUROC from C_GRID.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

C_GRID = [0.01, 0.1, 1.0, 10.0]


def _design(table: pd.DataFrame, cat_cols: list[str], X_clin: sp.csr_matrix | None, enc=None):
    cats = table[cat_cols].astype(str)
    if enc is None:
        enc = OneHotEncoder(handle_unknown="ignore").fit(cats)
    parts = [enc.transform(cats).tocsr()]
    if X_clin is not None:
        parts.append(X_clin)
    return sp.hstack(parts).tocsr(), enc


def per_hospital(df: pd.DataFrame, fn) -> float:
    vals = [fn(g.y, g.p) for _, g in df.groupby("hospitalid") if g.y.nunique() == 2]
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_ci(y, p, fn=roc_auc_score, n=1000, seed=0):
    r = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    out = []
    for _ in range(n):
        ix = r.integers(0, len(y), len(y))
        if len(np.unique(y[ix])) == 2:
            out.append(fn(y[ix], p[ix]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def evaluate(release: pd.DataFrame, X_clin: sp.csr_matrix | None, task: str, cat_cols: list[str],
             hospital: pd.Series, method: str) -> tuple[dict, pd.DataFrame]:
    """``release`` rows must be aligned with ``X_clin`` and contain ``split`` and ``task``.
    ``hospital`` is the true hospital of every row, used only for per-hospital scoring."""
    split = release["split"].to_numpy()
    y = release[task].to_numpy()
    tr, va, te = split == "train", split == "val", split == "test"
    X, enc = _design(release[tr], cat_cols, X_clin[tr] if X_clin is not None else None)
    Xall, _ = _design(release, cat_cols, X_clin, enc)
    warnings.filterwarnings("ignore", category=FutureWarning)
    best = None
    for C in C_GRID:
        m = LogisticRegression(C=C, max_iter=5000).fit(X, y[tr])
        a = roc_auc_score(y[va], m.predict_proba(Xall[va])[:, 1])
        if best is None or a > best[0]:
            best = (a, C, m)
    _, C, m = best
    p = m.predict_proba(Xall[te])[:, 1]
    d = pd.DataFrame(dict(y=y[te], p=p, hospitalid=hospital.to_numpy()[te]))
    lo, hi = bootstrap_ci(d.y, d.p)
    res = dict(method=method, task=task, C=C, val_auroc=best[0],
               test_auroc=roc_auc_score(d.y, d.p), test_auroc_ci_low=lo, test_auroc_ci_high=hi,
               test_auprc=average_precision_score(d.y, d.p), test_brier=brier_score_loss(d.y, d.p),
               mean_hospital_test_auroc=per_hospital(d, roc_auc_score),
               mean_hospital_test_auprc=per_hospital(d, average_precision_score))
    preds = pd.DataFrame(dict(method=method, task=task, adm=release["adm"].to_numpy()[te],
                              hospitalid=d.hospitalid, label=d.y, pred=d.p))
    return res, preds
