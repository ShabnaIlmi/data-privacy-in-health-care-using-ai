"""
GLORE: Grid Binary LOgistic REgression.

    Wu Y, Jiang X, Kim J, Ohno-Machado L. "Grid Binary LOgistic REgression (GLORE):
    building shared models without sharing data." JAMIA 2012;19:758-764.

Horizontally partitioned data: every site holds different patients with the same
features. Raw X and y never leave a Site object; the server only ever sees the
aggregates listed in each Site method, and every such message is recorded by Comms.

Contents
  Comms          log of every value crossing a site boundary (sender, receiver, name, shape, bytes)
  Site           one data holder; exposes only aggregate-returning methods
  fit            distributed Newton-Raphson (paper Section "Methods", Figure 2)
  hl_test        distributed Hosmer-Lemeshow C test (paper Algorithm 1)
  auc            distributed AUC (paper Algorithm 2)
  central_fit    pooled Newton-Raphson with identical init / stopping (baseline)
  metrics        AUROC + DeLong CI, AUPRC and the membership-inference attack (copied
                 from the group's shared evaluation code so numbers are directly comparable),
                 plus accuracy, F1, Brier, HL
"""
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm
from scipy.special import expit
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, roc_auc_score, roc_curve)

TOL = 1e-6        # paper: "10^-6 precision" (quantity not stated); here max |beta_new - beta| < 1e-6
MAX_ITER = 25
MAX_ABS_BETA = 30.0   # |beta| beyond this (odds ratio > 1e13) => separation
MAX_COND = 1e12       # condition number of the summed Hessian beyond this => near-singular


class GloreWarning(UserWarning):
    pass


def linpred(Xc, beta):
    """Linear predictor X beta, computed row by row so that identical records always get
    bit-identical values wherever they sit (a BLAS matrix-vector product can round the same
    row differently depending on its position, which silently breaks ties in the AUC and
    HL grouping when features are binary)."""
    return (np.asarray(Xc, float) * beta).sum(axis=1)


def predict_proba(X, beta):
    """P(y=1) for feature rows X (without the intercept column)."""
    X = np.asarray(X, float)
    return expit(linpred(np.column_stack([np.ones(len(X)), X]), beta))


# ============================================================================ comms
class Comms:
    """Records every message that crosses a site boundary."""

    def __init__(self):
        self.log = []
        self.round = 0

    def send(self, sender, receiver, name, value):
        a = np.asarray(value)
        self.log.append(dict(round=self.round, sender=sender, receiver=receiver, name=name,
                             shape=str(tuple(a.shape)), bytes=int(a.nbytes)))
        return value

    def table(self):
        return pd.DataFrame(self.log, columns=["round", "sender", "receiver", "name",
                                               "shape", "bytes"])

    def summary(self):
        t = self.table()
        return dict(rounds=int(t["round"].nunique()), messages=len(t),
                    bytes=int(t["bytes"].sum()))

    def shared(self):
        """What each party sent, aggregated by message name (for the README)."""
        t = self.table()
        t["party"] = np.where(t.sender == "server", "server", "site")
        out = (t.groupby(["party", "name"], sort=False)
                .agg(shape=("shape", lambda s: s.iloc[0] if s.nunique() == 1 else "(n_site,)"),
                     messages=("bytes", "size"), bytes=("bytes", "sum")).reset_index())
        return out


# ============================================================================ site
class Site:
    """One data holder. X and y are kept private (name-mangled, no accessor)."""

    def __init__(self, name, X, y):
        X = np.asarray(X, float)
        self.name = str(name)
        self.__X = np.column_stack([np.ones(len(X)), X])     # intercept column first
        self.__y = np.asarray(y, float).ravel()
        if len(self.__y) != len(self.__X):
            raise ValueError("X and y have different lengths")
        self.dim = self.__X.shape[1]

    # --- training ---------------------------------------------------------
    def local_stats(self, beta):
        """Gradient g_j = X_j'(y_j - p_j) and Hessian H_j = X_j' W_j X_j."""
        p = expit(linpred(self.__X, beta))
        g = self.__X.T @ (self.__y - p)
        H = (self.__X * (p * (1 - p))[:, None]).T @ self.__X
        return g, H

    # --- evaluation -------------------------------------------------------
    def predict(self, beta):
        return expit(linpred(self.__X, beta))

    def n_records(self):
        return len(self.__y)

    def n_counts(self):
        n1 = int(self.__y.sum())
        return n1, len(self.__y) - n1

    def hl_counts(self, group_idx, n_groups):
        """Number of y=1 records in each HL group (group_idx: one index per own record)."""
        return np.bincount(np.asarray(group_idx), weights=self.__y, minlength=n_groups)

    def rank_against_my_zeros(self, beta, preds):
        """For each prediction received from a peer: #own zero-labelled records with a
        smaller prediction + 0.5 * #equal."""
        z = np.sort(self.predict(beta)[self.__y == 0])
        lo = np.searchsorted(z, preds, side="left")
        hi = np.searchsorted(z, preds, side="right")
        return lo + 0.5 * (hi - lo)

    def rank_sum(self, ranks):
        """Sum, over own one-labelled records, of the ranks returned by all sites."""
        return float(np.asarray(ranks)[self.__y == 1].sum())

    def __repr__(self):
        return f"Site({self.name!r}, n={self.n_records()})"


# ============================================================================ fit
def fit(sites, tol=TOL, max_iter=MAX_ITER, comms=None, names=None, penalty=0.0):
    """Distributed Newton-Raphson. Returns a dict (see _result).

    penalty: optional ridge (L2) strength lambda, NOT part of the paper (default 0 = the
    paper's unpenalized GLORE). It is applied by the server to the summed gradient and
    Hessian (intercept unpenalized), so sites compute and send exactly the same aggregates
    as in plain GLORE. Needed only when features outnumber events (e.g. all eICU columns)."""
    comms = comms or Comms()
    t0 = time.perf_counter()
    m = sites[0].dim
    beta = np.zeros(m)
    path = [beta.copy()]
    status = "max_iter"
    for it in range(1, max_iter + 1):
        comms.round = it
        G, H = _collect(sites, beta, comms)
        G, H = _penalize(G, H, beta, penalty)
        problem = _check_hessian(H) if not penalty else None   # ridge => H positive definite
        if problem:
            status = problem
            break
        new = beta + np.linalg.solve(H, G)
        if not np.all(np.isfinite(new)) or np.max(np.abs(new)) > MAX_ABS_BETA:
            status = f"coefficients exploding (max |beta| = {np.max(np.abs(new)):.3g})"
            path.append(new)
            beta = new
            break
        delta = np.max(np.abs(new - beta))
        path.append(new)
        beta = new
        if delta < tol:
            status = "converged"
            break
    n_iter = len(path) - 1
    # variance-covariance at the final beta: one more round in which sites send H only
    comms.round = n_iter + 1
    _, H = _collect(sites, beta, comms, grad=False)
    _, H = _penalize(0.0, H, beta, penalty)
    return _result(beta, H, np.array(path), n_iter, status, comms,
                   time.perf_counter() - t0, names)


def _penalize(G, H, beta, penalty):
    """Ridge: objective loglik - (lambda/2)||beta[1:]||^2. No-op for penalty == 0."""
    if not penalty:
        return G, H
    d = np.full(len(beta), float(penalty))
    d[0] = 0.0                                   # intercept is not penalized
    return G - d * beta, H + np.diag(d)


def _collect(sites, beta, comms, grad=True):
    G, H = 0.0, 0.0
    for s in sites:
        comms.send("server", s.name, "beta", beta)
        g, h = s.local_stats(beta)
        if grad:
            G = G + comms.send(s.name, "server", "gradient", g)
        H = H + comms.send(s.name, "server", "hessian", h)
    return G, H


def _check_hessian(H):
    c = np.linalg.cond(H)
    if not np.isfinite(c) or c > MAX_COND:
        return f"near-singular Hessian (condition number {c:.3g})"
    return None


def _result(beta, H, path, n_iter, status, comms, seconds, names):
    if status != "converged":
        warnings.warn(f"GLORE stopped without convergence: {status}. Likely (quasi-)complete "
                      "separation or collinear features; coefficients are not reliable.",
                      GloreWarning, stacklevel=3)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.full_like(H, np.nan)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    names = list(names) if names is not None else [f"x{i}" for i in range(1, len(beta))]
    return dict(beta=beta, cov=cov, se=se, z=z, p=2 * stats.norm.sf(np.abs(z)),
                n_iter=n_iter, path=path, converged=status == "converged", status=status,
                comms=comms, seconds=seconds, names=["(Intercept)"] + names)


def coef_table(res):
    """Coefficient table with odds ratios and 95% CIs."""
    b, se = res["beta"], res["se"]
    q = stats.norm.ppf(0.975)
    return pd.DataFrame(dict(term=res["names"], coef=b, se=se, z=res["z"], p=res["p"],
                             odds_ratio=np.exp(b), or_lo=np.exp(b - q * se),
                             or_hi=np.exp(b + q * se)))


# ============================================================================ evaluation
def hl_groups(p, g=10, grouping="equal"):
    """Group index (0..k-1) for every prediction.
    equal    : stable sort, then g groups of (almost) equal size (paper's deciles)
    quantile : quantile cut-points; tied predictions stay in the same group
               (like R ResourceSelection::hoslem.test)."""
    p = np.asarray(p, float)
    if grouping == "equal":
        order = np.argsort(p, kind="stable")
        idx = np.empty(len(p), int)
        for k, part in enumerate(np.array_split(order, g)):
            idx[part] = k
        return idx, g
    if grouping == "quantile":
        breaks = np.unique(np.quantile(p, np.linspace(0, 1, g + 1)))
        idx = np.clip(np.searchsorted(breaks, p, side="left") - 1, 0, len(breaks) - 2)
        return idx, len(breaks) - 1
    raise ValueError("grouping must be 'equal' or 'quantile'")


def hl_from_counts(O, E, n, g):
    """HL C statistic from per-group observed events O, expected events E and sizes n.
    df = (number of non-empty groups formed) - 2: when tied predictions merge decile
    borders fewer than g groups exist, and g - 2 would overstate the df. (The paper
    does not state the df; with 10 groups this is the usual 8.)"""
    keep = n > 0
    O, E, n = O[keep], E[keep], n[keep]
    stat = float(np.sum((O - E) ** 2 / (E * (1 - E / n))))
    k = int(keep.sum())
    df = max(k - 2, 1)
    return dict(hl=stat, df=df, p=float(stats.chi2.sf(stat, df)), groups=k)


def hl_test(sites, beta, g=10, grouping="equal", comms=None):
    """Paper Algorithm 1: sites send predictions; server sorts and groups; sites return
    only their y=1 count per group."""
    comms = comms or Comms()
    comms.round += 1
    preds = []
    for s in sites:
        comms.send("server", s.name, "beta", beta)
        preds.append(comms.send(s.name, "server", "predictions", s.predict(beta)))
    p = np.concatenate(preds)
    idx, k = hl_groups(p, g, grouping)
    E = np.bincount(idx, weights=p, minlength=k)
    n = np.bincount(idx, minlength=k).astype(float)
    comms.round += 1
    O, start = np.zeros(k), 0
    for s, ps in zip(sites, preds):
        own = comms.send("server", s.name, "group_index", idx[start:start + len(ps)])
        start += len(ps)
        O += comms.send(s.name, "server", "events_per_group", s.hl_counts(own, k))
    return hl_from_counts(O, E, n, g)


def auc(sites, beta, comms=None):
    """Paper Algorithm 2: sites exchange (unlabelled) predictions peer to peer; each site
    sends the server only its rank sum and n1, n0."""
    comms = comms or Comms()
    comms.round += 1
    preds = {s.name: s.predict(beta) for s in sites}
    for s in sites:                      # every site learns beta
        comms.send("server", s.name, "beta", beta)
    comms.round += 1
    total, N1, N0 = 0.0, 0, 0
    for s in sites:
        ranks = np.zeros(len(preds[s.name]))
        for t in sites:                  # including itself (no message then)
            if t is s:
                ranks += t.rank_against_my_zeros(beta, preds[s.name])
            else:
                comms.send(s.name, t.name, "predictions", preds[s.name])
                ranks += comms.send(t.name, s.name, "ranks",
                                    t.rank_against_my_zeros(beta, preds[s.name]))
        n1, n0 = s.n_counts()
        total += comms.send(s.name, "server", "rank_sum", np.float64(s.rank_sum(ranks)))
        comms.send(s.name, "server", "n1_n0", np.array([n1, n0], np.int64))
        N1, N0 = N1 + n1, N0 + n0
    return total / (N1 * N0)


# ============================================================================ baseline
def central_fit(X, y, tol=TOL, max_iter=MAX_ITER, names=None, penalty=0.0):
    """Pooled Newton-Raphson; same init (zeros), update, stopping rule and optional ridge
    penalty as fit()."""
    t0 = time.perf_counter()
    Xc = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    y = np.asarray(y, float).ravel()
    beta = np.zeros(Xc.shape[1])
    path, status = [beta.copy()], "max_iter"
    for _ in range(max_iter):
        p = expit(linpred(Xc, beta))
        H = (Xc * (p * (1 - p))[:, None]).T @ Xc
        G, H = _penalize(Xc.T @ (y - p), H, beta, penalty)
        problem = _check_hessian(H) if not penalty else None
        if problem:
            status = problem
            break
        new = beta + np.linalg.solve(H, G)
        delta = np.max(np.abs(new - beta))
        path.append(new)
        beta = new
        if not np.all(np.isfinite(new)) or np.max(np.abs(new)) > MAX_ABS_BETA:
            status = "coefficients exploding"
            break
        if delta < tol:
            status = "converged"
            break
    p = expit(linpred(Xc, beta))
    H = (Xc * (p * (1 - p))[:, None]).T @ Xc
    _, H = _penalize(0.0, H, beta, penalty)
    return _result(beta, H, np.array(path), len(path) - 1, status, Comms(),
                   time.perf_counter() - t0, names)


def statsmodels_fit(X, y):
    import statsmodels.api as sm
    r = sm.Logit(np.asarray(y, float), sm.add_constant(np.asarray(X, float), has_constant="add")
                 ).fit(method="newton", tol=1e-12, maxiter=100, disp=0)
    return np.asarray(r.params), np.asarray(r.bse)


def sklearn_fit(X, y, penalty=0.0):
    """Reference fit. penalty=lambda > 0 -> sklearn L2 with C = 1/lambda: sklearn minimizes
    0.5||w||^2 + C * sum(loss) with the intercept unpenalized (lbfgs), the same optimum as
    fit(..., penalty=lambda)."""
    from sklearn.linear_model import LogisticRegression
    # unpenalized: C=inf is scikit-learn >= 1.8's spelling of the deprecated penalty=None
    with warnings.catch_warnings():     # sklearn 1.8 warns about its own C=inf mapping
        warnings.filterwarnings("ignore", message="Setting penalty=None will ignore")
        C = 1.0 / penalty if penalty else np.inf
        m = LogisticRegression(C=C, tol=1e-10, max_iter=10_000).fit(X, y)
    return np.r_[m.intercept_, m.coef_.ravel()]


def assert_equivalent(res, ref, tol=1e-8):
    """GLORE == centralized LR: coefficients and SE within tol."""
    db = np.max(np.abs(res["beta"] - ref["beta"]))
    ds = np.max(np.abs(res["se"] - ref["se"]))
    assert db < tol and ds < tol, f"GLORE != central: max|dbeta|={db:.2e}, max|dSE|={ds:.2e}"
    return db, ds


# ============================================================================ metrics
# --- The next block is copied unchanged from the group's shared evaluation code
# --- (FL/DP script) so that AUROC/AUPRC and DeLong CIs are identical across methods.
def auroc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def auprc(y, p):
    return float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def _midrank(x):
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong(y, preds):
    """Fast DeLong (Sun & Xu, 2014). Returns AUROCs and their covariance matrix."""
    y = np.asarray(y).astype(bool)
    m, n = y.sum(), (~y).sum()
    k = len(preds)
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r, p in enumerate(preds):
        p = np.asarray(p, float)
        x_, y_ = p[y], p[~y]
        tx[r], ty[r] = _midrank(x_), _midrank(y_)
        tz[r] = _midrank(np.concatenate([x_, y_]))
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def auc_ci(y, p):
    if len(np.unique(y)) < 2:
        return (float("nan"),) * 3
    a, c = delong(y, [p])
    h = norm.ppf(0.975) * np.sqrt(c[0, 0])
    return float(a[0]), float(max(0, a[0] - h)), float(min(1, a[0] + h))


def diff_ci(y, p_new, p_ref):
    """AUROC(p_new) - AUROC(p_ref) with a DeLong CI for correlated predictions."""
    if len(np.unique(y)) < 2:
        return (float("nan"),) * 4
    a, c = delong(y, [p_new, p_ref])
    d = a[0] - a[1]
    se = np.sqrt(max(c[0, 0] + c[1, 1] - 2 * c[0, 1], 0))
    h = norm.ppf(0.975) * se
    p = 2 * (1 - norm.cdf(abs(d) / se)) if se > 0 else float("nan")
    return float(d), float(d - h), float(d + h), float(p)
# --- end of copied block


# --- Membership-inference attack: copied unchanged from the group's shared evaluation
# --- code (mia.py, loss-threshold attack of Yeom et al. 2018), shared by all methods.
def bce(y, p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def attack(p_train, y_train, p_test, y_test, seed=0):
    rng = np.random.default_rng(seed)
    n = min(len(p_train), len(p_test))
    i_tr = rng.choice(len(p_train), n, replace=False)
    i_te = rng.choice(len(p_test), n, replace=False)
    score = -np.concatenate([bce(y_train[i_tr], p_train[i_tr]),
                             bce(y_test[i_te], p_test[i_te])])
    member = np.r_[np.ones(n), np.zeros(n)]
    fpr, tpr, _ = roc_curve(member, score)
    return dict(n_members=n, n_nonmembers=n,
                attack_auc=float(roc_auc_score(member, score)),
                attack_advantage=float(np.max(tpr - fpr)))
# --- end of copied block


def hl_pooled(y, p, g=10, grouping="equal"):
    """Hosmer-Lemeshow on pooled arrays (reference for the distributed version)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx, k = hl_groups(p, g, grouping)
    return hl_from_counts(np.bincount(idx, weights=y, minlength=k),
                          np.bincount(idx, weights=p, minlength=k),
                          np.bincount(idx, minlength=k).astype(float), g)


def metrics(y, p, threshold=0.5, grouping="equal"):
    """One row of evaluation metrics (definitions shared with the group's evaluation code)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)   # DeLong with a single event -> no CI
        a, lo, hi = auc_ci(y, p)
    if (y == 1).sum() < 2 or (y == 0).sum() < 2:
        lo = hi = float("nan")
    two = len(np.unique(y)) == 2
    hl = hl_pooled(y, p, grouping=grouping) if two and len(y) >= 10 else dict(hl=np.nan, p=np.nan)
    yhat = (p >= threshold).astype(int)
    return dict(n=len(y), n_pos=int(y.sum()), auroc=a, auroc_lo=lo, auroc_hi=hi,
                auprc=auprc(y, p), accuracy=float(accuracy_score(y, yhat)),
                f1=float(f1_score(y, yhat, zero_division=0)),
                brier=float(brier_score_loss(y, p)) if len(y) else np.nan,
                hl=hl["hl"], hl_p=hl["p"])
