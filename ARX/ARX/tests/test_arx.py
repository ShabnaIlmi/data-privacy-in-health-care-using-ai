"""Unit tests for the ARX re-implementation.  Run:  python -m pytest ARX/tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arx_eicu.anonymizer import ARXAnonymizer, ARXConfiguration  # noqa: E402
from arx_eicu.criteria import (DistinctLDiversity, DPresence, EntropyLDiversity,  # noqa: E402
                               EqualDistanceTCloseness, HierarchicalDistanceTCloseness, KAnonymity,
                               RecursiveCLDiversity)
from arx_eicu.hierarchy import flat_hierarchy, interval_hierarchy, mapping_hierarchy  # noqa: E402
from arx_eicu.risk import prosecutor_risk  # noqa: E402


def toy():
    # the paper's Figure 1 hierarchies: age (<=19, 20-60, >=61, *) and sex (value, *)
    r = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({"age": r.integers(1, 100, n).astype(str), "sex": r.choice(["male", "female"], n),
                       "dx": r.choice(["a1", "a2", "b1", "b2"], n, p=[.4, .3, .2, .1])})
    age = mapping_hierarchy("age", sorted(df.age.unique()),
                            [{str(a): ("<=19" if a <= 19 else "20-60" if a <= 60 else ">=61") for a in range(1, 100)}])
    sex = flat_hierarchy("sex", ["female", "male"])
    dxh = mapping_hierarchy("dx", ["a1", "a2", "b1", "b2"], [{"a1": "a", "a2": "a", "b1": "b", "b2": "b"}])
    return df, {"age": age, "sex": sex}, dxh


def brute_force_ok(df, qis, levels, h, k):
    g = df.copy()
    for q, l in zip(qis, levels):
        g[q] = h[q].generalize(g[q], l)
    return g.groupby(qis).size().min() >= k


def test_hierarchy_shapes():
    h = interval_hierarchy("x", ["1", "7", "15", "NA"], [5, 10], lower=0, upper=20)
    assert h.height == 4
    assert h.table["7"] == ["7", "[5-10)", "[0-10)", "*"]
    assert h.table["NA"] == ["NA", "NA", "NA", "*"]


def test_k_anonymity_matches_brute_force_and_pruning():
    df, h, _ = toy()
    an = ARXAnonymizer(df, ["age", "sex"], h)
    full = an.anonymize(ARXConfiguration([KAnonymity(10)], prune=False))
    pruned = an.anonymize(ARXConfiguration([KAnonymity(10)], prune=True))
    for lv, node in full.nodes.items():
        assert node.anonymous == brute_force_ok(df, ["age", "sex"], lv, h, 10)
        assert pruned.nodes[lv].anonymous == node.anonymous
    assert full.optimum.levels == pruned.optimum.levels
    assert pruned.n_checked <= full.n_checked
    out = full.get_output()
    assert out[~out._suppressed].groupby(["age", "sex"]).size().min() >= 10


def test_suppression_limit_respected():
    df, h, _ = toy()
    an = ARXAnonymizer(df, ["age", "sex"], h)
    res = an.anonymize(ARXConfiguration([KAnonymity(10)], max_outliers=0.05))
    assert res.optimum.suppressed <= 0.05 * len(df)
    out = res.get_output()
    assert out._suppressed.sum() == res.optimum.suppressed
    kept = out[~out._suppressed]
    assert kept.groupby(["age", "sex"]).size().min() >= 10
    # suppression lets ARX keep at least as much detail as without it
    no_sup = an.anonymize(ARXConfiguration([KAnonymity(10)]))
    assert sum(res.optimum.levels) <= sum(no_sup.optimum.levels)


@pytest.mark.parametrize("crit", [DistinctLDiversity(3), EntropyLDiversity(2.5), RecursiveCLDiversity(3, 2),
                                  EqualDistanceTCloseness(0.15)])
def test_sensitive_criteria_hold_in_output(crit):
    df, h, dxh = toy()
    an = ARXAnonymizer(df, ["age", "sex"], h, sensitive="dx", sensitive_hierarchy=dxh)
    res = an.anonymize(ARXConfiguration([crit], max_outliers=0.05))
    out = res.get_output()
    kept = out[~out._suppressed]
    overall = df.dx.value_counts(normalize=True)
    for _, g in kept.groupby(["age", "sex"]):
        c = g.dx.value_counts()
        if isinstance(crit, DistinctLDiversity):
            assert len(c) >= 3
        elif isinstance(crit, EntropyLDiversity):
            p = c / c.sum()
            assert -(p * np.log(p)).sum() >= np.log(2.5) - 1e-9
        elif isinstance(crit, RecursiveCLDiversity):
            assert c.iloc[0] < 3 * c.iloc[1:].sum()
        else:
            p = (c / c.sum()).reindex(overall.index, fill_value=0)
            assert 0.5 * (p - overall).abs().sum() <= 0.15 + 1e-9


def test_hierarchical_emd_known_values():
    # Li et al.: identical distributions -> 0; all mass moved across the root -> 1
    _, _, dxh = toy()
    c = HierarchicalDistanceTCloseness(1.0, dxh, ["a1", "a2", "b1", "b2"])
    c.overall = np.array([0.5, 0.5, 0, 0])
    sens = np.array([[5, 5, 0, 0], [0, 0, 10, 0], [10, 0, 0, 0]])
    # recover the cost by testing thresholds
    def cost(row):
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            c.t = mid
            lo, hi = (lo, mid) if c.class_ok(None, None, row[None])[0] else (mid, hi)
        return hi
    assert cost(sens[0]) == pytest.approx(0, abs=1e-6)
    assert cost(sens[1]) == pytest.approx(1, abs=1e-6)
    assert cost(sens[2]) == pytest.approx(0.25, abs=1e-6)  # 0.5 moved within subtree "a" (height 1 of 2)


def test_delta_presence():
    df, h, _ = toy()
    sub = np.random.default_rng(0).random(len(df)) < 0.3
    an = ARXAnonymizer(df, ["age", "sex"], h, subset=sub)
    res = an.anonymize(ARXConfiguration([DPresence(0.1, 0.5)], max_outliers=0.05))
    assert res.optimum is not None
    lv = res.optimum.levels
    g = df.copy()
    for q, l in zip(["age", "sex"], lv):
        g[q] = h[q].generalize(g[q], l)
    g["sub"] = sub
    out = res.get_output()
    sup_classes = set(out[out._suppressed]._class)
    ids = an._classes(lv)
    for cid in set(ids[sub]) - sup_classes:
        d = sub[ids == cid].mean()
        assert 0.1 - 1e-9 <= d <= 0.5 + 1e-9


def test_risk_of_k_anonymous_release():
    df, h, _ = toy()
    an = ARXAnonymizer(df, ["age", "sex"], h)
    out = an.anonymize(ARXConfiguration([KAnonymity(5)])).get_output()
    assert prosecutor_risk(out, ["age", "sex"])["max_risk"] <= 1 / 5 + 1e-12
