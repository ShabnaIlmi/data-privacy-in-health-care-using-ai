"""
Shared experiment code for every dataset (run_eicu.py, run_uci.py, ...).

standard_run() produces the same outputs for each dataset, under results/<dataset>/:
    summary.json
    0_data/             dataset-specific files (split ids, missingness, preprocessing)
    1_model/            coefficients (train split, all data) vs centralized and statsmodels
    2_performance/      test metrics per site + pooled, AUROC plot
    3_privacy/          communication log, single-record leakage demo, membership
                        inference attack, predictions (p_train, y_train, p_test, y_test)
    4_site_partitions/  1 site vs random 2 sites vs real sites -> same model

Every fit asserts GLORE == centralized Newton-Raphson (coefficients and SE within 1e-8)
and that the distributed AUC / HL equal their pooled values.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import yaml

import glore

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"   # categorical slots 1-2, neutral


# ============================================================================ config / io
def load_config(path=os.path.join(HERE, "config.yaml")):
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["root"] = HERE
    cfg["results"] = os.path.join(HERE, cfg.get("results", "results"))
    return cfg


def data_path(cfg, *parts):
    return os.path.join(cfg["root"], *parts)


def out(cfg, *parts):
    """Path inside results/, creating the folder: out(cfg, "uci", "1_model", "x.csv")."""
    path = os.path.join(cfg["results"], *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def save(df, path):
    df.to_csv(path, index=False)
    return df


def _jsonable(o):
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.floating):
        return float(o)
    return str(o)


# ============================================================================ splits / preprocessing
def split_ids(df, site_col, y_col="y", seed=0, frac=(0.8, 0.1, 0.1)):
    """train/val/test = 80/10/10 within every site, stratified by outcome
    (same proportions as the group's shared eICU split). Returns a Series aligned to df."""
    rng = np.random.default_rng(seed)
    res = pd.Series("", index=df.index, dtype=object)
    for _, g in df.groupby([site_col, y_col], sort=True):
        idx = rng.permutation(g.index.to_numpy())
        n = len(idx)
        n_tr, n_va = int(round(frac[0] * n)), int(round(frac[1] * n))
        res[idx[:n_tr]] = "train"
        res[idx[n_tr:n_tr + n_va]] = "val"
        res[idx[n_tr + n_va:]] = "test"
    return res


def site_moments(df, cols):
    """What one site shares for preprocessing: per column n (non-missing), sum x, sum x^2."""
    x = df[cols].astype(float)
    return pd.DataFrame(dict(n=x.notna().sum(), s1=x.sum(), s2=(x ** 2).sum()))


def federated_prep(parts, cols_impute, cols_standardise):
    """Pooled mean imputation and z-scoring computed only from per-site moments.

    parts: list of DataFrames (one per site) the statistics are learned from.
    Mean and SD use observed (non-missing) values: the mean is exact from (n, sum x),
    the SD from (n, sum x, sum x^2). Returns (transform(df) -> df, moments table)."""
    cols = list(dict.fromkeys(list(cols_impute) + list(cols_standardise)))
    tot = sum(site_moments(d, cols) for d in parts)
    mean = tot.s1 / tot.n
    sd = np.sqrt((tot.s2 - tot.n * mean ** 2) / (tot.n - 1))

    def transform(df):
        df = df.copy()
        for c in cols_impute:
            df[c] = df[c].astype(float).fillna(mean[c])
        for c in cols_standardise:
            df[c] = (df[c].astype(float) - mean[c]) / sd[c]
        return df

    return transform, pd.DataFrame(dict(variable=cols, n_observed=tot.n.values,
                                        mean=mean.values, sd=sd.values))


def random_partition(parts, k, seed=0):
    """Re-assign the pooled records to k random sites (seeded)."""
    allr = pd.concat([d for _, d in parts], ignore_index=True)
    lab = np.random.default_rng(seed).permutation(len(allr)) % k
    return [(f"random{j + 1}", allr[lab == j].reset_index(drop=True)) for j in range(k)]


# ============================================================================ fitting
def make_sites(parts, features):
    """[(name, df)] -> list of glore.Site (X = features, y = 'y')."""
    return [glore.Site(name, d[features].to_numpy(float), d["y"].to_numpy(float))
            for name, d in parts]


def pooled(parts, features):
    X = np.vstack([d[features].to_numpy(float) for _, d in parts])
    y = np.concatenate([d["y"].to_numpy(float) for _, d in parts])
    return X, y


def predict(beta, df, features):
    return glore.predict_proba(df[features].to_numpy(float), beta)


def check_evaluation(sites, beta, X, y, groupings=("equal", "quantile"), comms=None):
    """Distributed AUC / HL must equal their pooled counterparts."""
    p = glore.predict_proba(X, beta)
    a_dist, a_pool = glore.auc(sites, beta, comms=comms), glore.auroc(y, p)
    assert abs(a_dist - a_pool) < 1e-12, f"AUC distributed {a_dist} != pooled {a_pool}"
    res = dict(auc=a_dist)
    for gr in groupings:
        h_dist = glore.hl_test(sites, beta, grouping=gr, comms=comms)
        h_pool = glore.hl_pooled(y, p, grouping=gr)
        assert abs(h_dist["hl"] - h_pool["hl"]) < 1e-9, f"HL ({gr}) distributed != pooled"
        res[f"hl_{gr}"], res[f"hl_{gr}_p"] = h_dist["hl"], h_dist["p"]
    return res


def fit_checked(parts, features, comms=None, penalty=0.0):
    """GLORE fit + centralized reference; asserts equivalence (beta, SE within 1e-8)
    and that distributed AUC / HL equal the pooled values."""
    comms = comms or glore.Comms()
    sites = make_sites(parts, features)
    X, y = pooled(parts, features)
    res = glore.fit(sites, names=features, comms=comms, penalty=penalty)
    if not res["converged"]:
        raise RuntimeError(f"GLORE did not converge: {res['status']}")
    ref = glore.central_fit(X, y, names=features, penalty=penalty)
    db, ds = glore.assert_equivalent(res, ref)
    ev = check_evaluation(sites, res["beta"], X, y, comms=comms)
    return dict(res=res, ref=ref, ev=ev, X=X, y=y, max_dbeta=db, max_dse=ds, penalty=penalty)


def coef_compare(fc):
    """Coefficient table: GLORE (with OR + 95% CI) vs centralized vs statsmodels
    (unpenalized) or scikit-learn L2 with C = 1/lambda (ridge; no SE available there)."""
    t = glore.coef_table(fc["res"])
    t["central_coef"], t["central_se"] = fc["ref"]["beta"], fc["ref"]["se"]
    if fc.get("penalty"):
        t["sklearn_l2_coef"] = glore.sklearn_fit(fc["X"], fc["y"], penalty=fc["penalty"])
        t["absdiff_central"] = np.abs(t.coef - t.central_coef)
        t["absdiff_sklearn_l2"] = np.abs(t.coef - t.sklearn_l2_coef)
        return t
    sm_b, sm_se = glore.statsmodels_fit(fc["X"], fc["y"])
    t["statsmodels_coef"], t["statsmodels_se"] = sm_b, sm_se
    t["absdiff_central"] = np.abs(t.coef - t.central_coef)
    t["absdiff_statsmodels"] = np.abs(t.coef - t.statsmodels_coef)
    return t


def local_fit(df, features, penalty=0.0):
    """Ordinary LR on one site's own training data (the 'local' baseline).
    Returns (beta, status); beta is None when the site's data separate."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", glore.GloreWarning)
        r = glore.central_fit(df[features].to_numpy(float), df["y"].to_numpy(float),
                              penalty=penalty)
    return (r["beta"] if r["converged"] else None), r["status"]


def select_penalty(tr_parts, va_parts, features, grid):
    """Ridge strength for GLORE, chosen like the group's central model (pfohl_fl_dp.py
    run_central): highest pooled validation AUROC. The validation AUROC is itself computed
    with the distributed AUC (paper Algorithm 2). Returns (best lambda, table)."""
    rows = []
    va_sites = make_sites(va_parts, features)
    for lam in grid:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", glore.GloreWarning)
            r = glore.fit(make_sites(tr_parts, features), names=features, penalty=lam)
        rows.append(dict(penalty=lam, converged=r["converged"], iterations=r["n_iter"],
                         val_auroc=glore.auc(va_sites, r["beta"]) if r["converged"] else np.nan))
    t = pd.DataFrame(rows)
    return float(t.loc[t.val_auroc.idxmax(), "penalty"]), t


def select_local_penalties(tr_parts, va_parts, features, grid):
    """Per-site ridge strength for the local baseline, chosen like the group's local models
    (pfohl_fl_dp.py run_local): highest validation AUROC on the site's own validation split."""
    best, rows = {}, []
    for (name, tr), (_, va) in zip(tr_parts, va_parts):
        for lam in grid:
            b, status = local_fit(tr, features, penalty=lam)
            a = glore.auroc(va.y.to_numpy(), predict(b, va, features)) if b is not None else np.nan
            rows.append(dict(site=name, penalty=lam, status=status, val_auroc=a))
            if b is not None and (name not in best or a > best[name][1]
                                  or np.isnan(best[name][1])):
                best[name] = (lam, a)
    return {k: v[0] for k, v in best.items()}, pd.DataFrame(rows)


# ============================================================================ tables
def site_table(tr_parts, te_parts, features, beta, grouping="equal", local_penalties=None):
    """Table 1 layout of the group's evaluation: per-site test metrics of GLORE vs the
    site's local model, plus a pooled row. local_penalties: optional {site: ridge lambda}
    for the local models (default: unpenalized)."""
    rows, Y, PG = [], [], []
    for (name, tr), (_, te) in zip(tr_parts, te_parts):
        p_g = predict(beta, te, features)
        lam = (local_penalties or {}).get(name, 0.0)
        b_loc, status = local_fit(tr, features, penalty=lam)
        row = dict(site=name, n_train=len(tr), n_train_pos=int(tr.y.sum()),
                   **{f"glore_{k}": v for k, v in glore.metrics(te.y, p_g, grouping=grouping).items()},
                   local_status=status)
        if local_penalties is not None:
            row["local_penalty"] = lam
        row["n_test"], row["n_test_pos"] = row.pop("glore_n"), row.pop("glore_n_pos")
        if b_loc is not None:
            p_l = predict(b_loc, te, features)
            m = glore.metrics(te.y, p_l, grouping=grouping)
            row.update({f"local_{k}": v for k, v in m.items() if k not in ("n", "n_pos")})
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                d, lo, hi, p = glore.diff_ci(te.y.to_numpy(), p_g, p_l)
            row.update(glore_minus_local=d, diff_lo=lo, diff_hi=hi, diff_p=p,
                       significant=bool(lo > 0 or hi < 0))
        rows.append(row)
        Y.append(te.y.to_numpy())
        PG.append(p_g)
    t = pd.DataFrame(rows)
    pr = dict(site="pooled", n_train=int(t.n_train.sum()), n_train_pos=int(t.n_train_pos.sum()),
              **{f"glore_{k}": v for k, v in glore.metrics(np.concatenate(Y), np.concatenate(PG),
                                                           grouping=grouping).items()})
    pr["n_test"], pr["n_test_pos"] = pr.pop("glore_n"), pr.pop("glore_n_pos")
    t = pd.concat([t, pd.DataFrame([pr])], ignore_index=True)
    front = ["site", "n_train", "n_train_pos", "n_test", "n_test_pos"]
    return t[front + [c for c in t.columns if c not in front]]


def group_summary(t):
    """Summary fields named as in the group's shared *_summary.json."""
    s = t[t.site != "pooled"]
    res = dict(n_sites=len(s), mean_test_auroc=float(np.nanmean(s.glore_auroc)),
               mean_test_auprc=float(np.nanmean(s.glore_auprc)), epsilon="no DP (exact, noise-free)")
    if "glore_minus_local" in s:
        res.update(local_estimable=int(s.glore_minus_local.notna().sum()),
                   improves_on_local=int((s.glore_minus_local > 0).sum()),
                   significantly_better=int((s.diff_lo > 0).sum()),
                   significantly_worse=int((s.diff_hi < 0).sum()))
    else:
        res.update(local_estimable=0)
    return res


def leakage_demo(record, features):
    """A site holding one record: at beta = 0 its gradient is [1, x] * (y - 0.5), so the
    server recovers y = g0 + 0.5 and x = g[1:] / g0 exactly."""
    g, _ = glore.Site("tiny", record[features].to_numpy(float),
                      record.y.to_numpy(float)).local_stats(np.zeros(len(features) + 1))
    t = pd.DataFrame(dict(item=["y"] + list(features),
                          true_value=[float(record.y.iloc[0])] + record[features].iloc[0].astype(float).tolist(),
                          recovered_from_gradient=[g[0] + 0.5] + list(g[1:] / g[0])))
    t["exact"] = np.isclose(t.true_value, t.recovered_from_gradient)
    return t


# ============================================================================ the standard run
def standard_run(cfg, name, parts, features, title, partitions=None, verbose=True, extra=None,
                 penalty=0.0, local_penalties=None):
    """Run every GLORE output for one dataset.

    parts      [(site, df)] with feature columns, "y" and "split" (train/val/test), already
               preprocessed for the comparison mode
    partitions optional [(label, train_parts)] alternative site splits of the training data;
               default: 1 pooled site and 2 random sites
    extra      optional dict(paper_parts=[(site, df)]) preprocessed on all data for the paper
               mode (default: parts).
    penalty    ridge lambda for GLORE (default 0 = the paper's unpenalized GLORE)
    local_penalties  optional {site: lambda} for the local baselines (default unpenalized)"""
    P = lambda sub, fname: out(cfg, name, sub, fname)
    F = list(features)
    by = lambda s: [(n, d[d.split == s].reset_index(drop=True)) for n, d in parts]
    tr, te = by("train"), by("test")
    summary = dict(features=F if len(F) <= 100 else f"{len(F)} columns (see vocab)",
                   n_features=len(F))
    if penalty:
        summary["ridge_penalty"] = dict(
            penalty=penalty, note="GLORE extension (not in the paper): server adds the L2 "
            "penalty to the summed gradient/Hessian; SE, z and p are from the penalized "
            "Hessian and are not valid for inference")

    # --- 1. paper mode: all records, in-sample HL and AUC ------------------------
    paper_parts = (extra or {}).get("paper_parts", parts)
    fa = fit_checked(paper_parts, F, penalty=penalty)
    save(coef_compare(fa), P("1_model", "coefficients_all_data.csv"))
    summary["paper_mode"] = dict(n=len(fa["y"]), events=int(fa["y"].sum()),
                                 iterations=fa["res"]["n_iter"], **fa["ev"],
                                 max_absdiff_beta_central=fa["max_dbeta"],
                                 max_absdiff_se_central=fa["max_dse"])

    # --- 2. comparison mode: train split -> test split ----------------------------
    comms = glore.Comms()
    ft = fit_checked(tr, F, comms=comms, penalty=penalty)
    coefs = save(coef_compare(ft), P("1_model", "coefficients_train.csv"))
    table = save(site_table(tr, te, F, ft["res"]["beta"], local_penalties=local_penalties),
                 P("2_performance", "test_by_site.csv"))
    summary["comparison_mode"] = dict(iterations=ft["res"]["n_iter"],
                                      train_in_sample=ft["ev"], **group_summary(table),
                                      pooled_test=table[table.site == "pooled"].iloc[0]
                                      .dropna().to_dict(),
                                      comms=comms.summary(), fit_seconds=ft["res"]["seconds"])
    plot_site_auroc(table, P("2_performance", "test_auroc.png"),
                    f"{title}: test AUROC per site (95% DeLong CI)")

    # --- 3. privacy ----------------------------------------------------------------
    save(comms.shared(), P("3_privacy", "communication.csv"))
    b = ft["res"]["beta"]
    Xtr, ytr = pooled(tr, F)
    Xte, yte = pooled(te, F)
    lin = lambda X: glore.predict_proba(X, b)
    np.savez(P("3_privacy", "predictions.npz"), p_train=lin(Xtr), y_train=ytr,
             p_test=lin(Xte), y_test=yte)            # format of the group's mia.py
    mia = glore.attack(lin(Xtr), ytr, lin(Xte), yte, seed=0)
    save(pd.DataFrame([dict(method="GLORE", **mia)]), P("3_privacy", "membership_inference.csv"))
    summary["membership_inference"] = mia
    leak = save(leakage_demo(tr[0][1].iloc[[0]], F), P("3_privacy", "leakage_demo.csv"))
    summary["leakage_demo_all_recovered"] = bool(leak.exact.all())

    # --- 4. the site partition does not change the model ----------------------------
    alts = partitions or [("1 site (pooled)", [("all", pd.concat([d for _, d in tr], ignore_index=True))]),
                          ("random 2 sites", random_partition(tr, 2, seed=0))]
    rows, times = [], {}
    for label, p in alts + [(f"{len(tr)} real sites", tr)]:
        c = glore.Comms()
        r = glore.fit(make_sites(p, F), names=F, comms=c, penalty=penalty)
        rows.append(dict(partition=label, n_sites=len(p), converged=r["converged"],
                         iterations=r["n_iter"], **c.summary(),
                         max_absdiff_beta_vs_real_sites=float(np.max(np.abs(r["beta"] - b))),
                         max_absdiff_se_vs_real_sites=float(np.max(np.abs(r["se"] - ft["res"]["se"])))))
        times[label] = r["seconds"]
    parts_t = save(pd.DataFrame(rows), P("4_site_partitions", "partitions.csv"))
    assert (parts_t.max_absdiff_beta_vs_real_sites < 1e-8).all()
    summary["partition_fit_seconds"] = times

    with open(out(cfg, name, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=_jsonable)
    if verbose:
        print(json.dumps(summary, indent=2, default=_jsonable))
    return dict(coefs=coefs, table=table, partitions=parts_t, leak=leak,
                comms=comms.shared(), summary=summary, paper_fit=fa)


# ============================================================================ plots
def plot_site_auroc(t, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = t.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(t) + 1.6))
    y = np.arange(len(t))
    err = lambda a, lo, hi: [np.nan_to_num(a - lo), np.nan_to_num(hi - a)]
    ax.errorbar(t.glore_auroc, y + 0.12, xerr=err(t.glore_auroc, t.glore_auroc_lo, t.glore_auroc_hi),
                fmt="o", ms=8, color=BLUE, elinewidth=2, capsize=0, label="GLORE (shared model)")
    if "local_auroc" in t:
        ax.errorbar(t.local_auroc, y - 0.12, xerr=err(t.local_auroc, t.local_auroc_lo, t.local_auroc_hi),
                    fmt="s", ms=8, color=ORANGE, elinewidth=2, capsize=0,
                    label="Local LR (site's own data)")
    for yi, (st, site) in enumerate(zip(t.get("local_status"), t.site)):
        if site != "pooled" and isinstance(st, str) and st != "converged":
            ax.text(0.02, yi - 0.12, "local LR not estimable (separation)", va="center",
                    fontsize=8, color="#666666")
    ax.axvline(0.5, color=GREY, lw=1, ls=":")
    ax.set_yticks(y, [f"{s}  (n={n}, events={e})" for s, n, e in
                      zip(t.site, t.n_test, t.n_test_pos)])
    ax.set_xlabel("Test AUROC")
    ax.set_xlim(0, 1.02)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_paths(res, ref, terms, path, title, truth=None):
    """Convergence path of selected coefficients, GLORE vs centralized."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(terms), figsize=(3.4 * len(terms), 3.0), sharey=True)
    it = np.arange(len(res["path"]))
    for ax, t in zip(np.atleast_1d(axes), terms):
        j = res["names"].index(t)
        if truth is not None:
            ax.axhline(truth, color=GREY, lw=1, ls=":", zorder=0)
        ax.plot(it, ref["path"][:, j], color=ORANGE, lw=2, label="Centralized")
        ax.plot(it, res["path"][:, j], color=BLUE, lw=0, marker="o", ms=8, mfc="none",
                mew=2, label="GLORE")
        ax.set_title(t, fontsize=11)
        ax.set_xlabel("Iteration")
        ax.set_xticks(it)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    np.atleast_1d(axes)[0].set_ylabel("Coefficient estimate")
    np.atleast_1d(axes)[-1].legend(frameon=False, loc="lower right")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
