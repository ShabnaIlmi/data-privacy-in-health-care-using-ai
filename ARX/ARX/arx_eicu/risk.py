"""Privacy (risk) metrics for an anonymized release.

The ARX paper (2014) measures data utility only; the risk analysis below follows the
prosecutor attacker model that ARX added later and that the group compares across methods:
an attacker knows a target's quasi-identifiers and that the target is in the release.

Identity disclosure  re-identification probability of a record = 1 / size of its class
                     (suppressed records cannot be linked)
Attribute disclosure share of records whose class has a single sensitive value
                     (an attacker learns the value without re-identifying the record)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def prosecutor_risk(release: pd.DataFrame, qis: list[str], threshold: float = 0.2) -> dict:
    kept = release[~release["_suppressed"]] if "_suppressed" in release else release
    n = len(release)
    if len(kept) == 0:
        return dict(max_risk=0.0, avg_risk=0.0, records_at_risk=0.0, unique_records=0.0,
                    success_rate=0.0)
    sizes = kept.groupby(qis, dropna=False)[qis[0]].transform("size").to_numpy()
    risk = 1.0 / sizes
    return dict(
        max_risk=float(risk.max()),
        # expected share of records an attacker re-identifies when targeting each record
        # (suppressed records count as 0): the "success rate" in ARX's prosecutor model
        success_rate=float(risk.sum() / n),
        avg_risk=float(risk.mean()),
        records_at_risk=float((risk > threshold).sum() / n),
        unique_records=float((sizes == 1).sum() / n),
    )


def attribute_disclosure(release: pd.DataFrame, qis: list[str], sensitive: str) -> dict:
    kept = release[~release["_suppressed"]] if "_suppressed" in release else release
    n = len(release)
    if len(kept) == 0:
        return dict(homogeneous_records=0.0, max_class_confidence=0.0)
    g = kept.groupby(qis, dropna=False)[sensitive]
    distinct = g.transform("nunique").to_numpy()
    # confidence of the attacker's best guess of the sensitive value within the class
    conf = g.transform(lambda s: s.value_counts(normalize=True).iloc[0]).to_numpy()
    return dict(homogeneous_records=float((distinct == 1).sum() / n),
                avg_class_confidence=float(conf.mean()),
                max_class_confidence=float(conf.max()))


def original_risk(data: pd.DataFrame, qis: list[str], sensitive: str | None) -> dict:
    d = data.copy()
    d["_suppressed"] = False
    r = prosecutor_risk(d, qis)
    if sensitive:
        r.update(attribute_disclosure(d, qis, sensitive))
    return r
