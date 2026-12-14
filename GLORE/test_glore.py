import warnings
import numpy as np
from sklearn.metrics import roc_auc_score

import glore


def _sim(seed=1, n_sites=2, n=1000, m=9):
    """Small random data, only to unit-test the code (not an experiment)."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, m))
    y = rng.binomial(1, glore.expit(1 + X.sum(1)))
    parts = np.array_split(np.arange(n), n_sites)
    return [glore.Site(f"s{k}", X[p], y[p]) for k, p in enumerate(parts)], X, y


def test_glore_equals_central_and_statsmodels():
    for run_id in (1, 2, 3):
        sites, X, y = _sim(run_id)
        res, ref = glore.fit(sites), glore.central_fit(X, y)
        assert res["converged"] and res["n_iter"] == ref["n_iter"]
        glore.assert_equivalent(res, ref, tol=1e-8)
        np.testing.assert_allclose(res["path"], ref["path"], atol=1e-12)
        b, se = glore.statsmodels_fit(X, y)
        np.testing.assert_allclose(res["beta"], b, atol=1e-6)
        np.testing.assert_allclose(res["se"], se, atol=1e-6)


def test_number_of_sites_does_not_change_the_model():
    base = glore.fit(_sim(7, 1)[0])
    for k in (2, 5, 10):
        glore.assert_equivalent(glore.fit(_sim(7, k)[0]), base, tol=1e-8)


def test_distributed_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 3, size=(300, 2)).astype(float)      # discrete -> many tied predictions
    y = rng.binomial(1, 0.4, 300)
    sites = [glore.Site("a", X[:100], y[:100]), glore.Site("b", X[100:220], y[100:220]),
             glore.Site("c", X[220:], y[220:])]
    beta = np.array([-0.3, 0.5, -0.2])
    p = glore.predict_proba(X, beta)
    assert len(np.unique(p)) < 10
    assert abs(glore.auc(sites, beta) - roc_auc_score(y, p)) < 1e-12


def test_distributed_hl_matches_pooled():
    rng = np.random.default_rng(1)
    X = np.round(rng.standard_normal((500, 3)), 1)
    y = rng.binomial(1, 0.3, 500)
    sites = [glore.Site("a", X[:250], y[:250]), glore.Site("b", X[250:], y[250:])]
    beta = glore.fit(sites)["beta"]
    p = glore.predict_proba(X, beta)
    for gr in ("equal", "quantile"):
        assert abs(glore.hl_test(sites, beta, grouping=gr)["hl"]
                   - glore.hl_pooled(y, p, grouping=gr)["hl"]) < 1e-9


def test_identical_records_get_identical_predictions_at_any_site():
    """Binary features -> many identical records; their predictions must tie exactly,
    whichever site holds them (otherwise distributed and pooled AUC/HL drift apart)."""
    rng = np.random.default_rng(3)
    X = rng.integers(0, 2, size=(1253, 9)).astype(float)
    y = rng.binomial(1, 0.25, 1253)
    for _ in range(50):
        beta = rng.normal(0, 3, 10)
        sites = [glore.Site("a", X[:627], y[:627]), glore.Site("b", X[627:], y[627:])]
        p_sites = np.concatenate([s.predict(beta) for s in sites])
        p_pool = glore.predict_proba(X, beta)
        assert np.array_equal(p_sites, p_pool)
        pos, neg = p_pool[y == 1], p_pool[y == 0]
        brute = ((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg))
        assert abs(glore.auc(sites, beta) - brute) < 1e-12


def test_quantile_grouping_keeps_ties_together():
    p = np.repeat([0.1, 0.2, 0.3, 0.4], [30, 30, 30, 10])
    idx, _ = glore.hl_groups(p, 10, "quantile")
    for v in np.unique(p):
        assert len(np.unique(idx[p == v])) == 1


def test_separation_is_detected():
    x = np.r_[np.linspace(-3, -0.1, 50), np.linspace(0.1, 3, 50)][:, None]
    y = (x[:, 0] > 0).astype(float)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = glore.fit([glore.Site("a", x[::2], y[::2]), glore.Site("b", x[1::2], y[1::2])])
    assert not res["converged"]
    assert any(issubclass(i.category, glore.GloreWarning) for i in w)


def test_site_does_not_expose_raw_data():
    s = glore.Site("a", np.eye(3), [0, 1, 0])
    public = [a for a in dir(s) if not a.startswith("_")]
    assert not any(a.lower() in ("x", "y", "data") for a in public)
    assert set(public) == {"name", "dim", "local_stats", "predict", "n_records", "n_counts",
                           "hl_counts", "rank_against_my_zeros", "rank_sum"}


def test_comms_never_carries_raw_rows():
    sites, X, y = _sim(1)
    c = glore.Comms()
    res = glore.fit(sites, comms=c)
    glore.hl_test(sites, res["beta"], comms=c)
    glore.auc(sites, res["beta"], comms=c)
    t = c.table()
    assert not t.name.isin(["X", "y", "labels"]).any()
    # site -> server messages during training are only m-vectors and m x m matrices
    m = sites[0].dim
    train = t[(t.sender != "server") & t.name.isin(["gradient", "hessian"])]
    assert set(train["shape"]) == {str((m,)), str((m, m))}


def test_ridge_glore_equals_central_and_sklearn():
    """Ridge extension: distributed == pooled ridge Newton-Raphson == sklearn L2 (C=1/lambda),
    also with more features than records (where unpenalized GLORE cannot run)."""
    for n, m, lam in ((1000, 9, 3.0), (120, 200, 10.0)):
        rng = np.random.default_rng(5)
        X = rng.integers(0, 2, size=(n, m)).astype(float)
        y = rng.binomial(1, 0.3, n)
        parts = np.array_split(np.arange(n), 3)
        res = glore.fit([glore.Site(f"s{k}", X[p], y[p]) for k, p in enumerate(parts)], penalty=lam)
        ref = glore.central_fit(X, y, penalty=lam)
        assert res["converged"]
        glore.assert_equivalent(res, ref, tol=1e-8)
        np.testing.assert_allclose(res["beta"], glore.sklearn_fit(X, y, penalty=lam), atol=1e-5)
        one = glore.fit([glore.Site("all", X, y)], penalty=lam)
        glore.assert_equivalent(res, one, tol=1e-8)


def test_penalty_zero_is_plain_glore():
    sites, X, y = _sim(2)
    a, b = glore.fit(sites), glore.fit(sites, penalty=0.0)
    assert np.array_equal(a["beta"], b["beta"]) and np.array_equal(a["se"], b["se"])


def test_hl_df_uses_groups_formed():
    """Tied predictions can merge decile borders; df must be (groups formed) - 2."""
    p = np.repeat([0.1, 0.2, 0.3, 0.4], [30, 30, 30, 10])
    y = (np.random.default_rng(0).random(len(p)) < p).astype(float)
    h = glore.hl_pooled(y, p, grouping="quantile")
    assert h["groups"] < 10 and h["df"] == h["groups"] - 2
    assert glore.hl_pooled(np.r_[y, y], np.r_[p, p] + np.linspace(0, 1e-3, 200))["df"] == 8


if __name__ == "__main__":
    import sys
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:                          # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {e!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(bool(failed))
