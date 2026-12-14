import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import common
import glore

# Paper Table 2 (estimate, SE, z, p), HL C test, AUC and iterations, as printed.
PAPER = pd.DataFrame([
    ("(Intercept)", "Intercept", -4.3485, 0.2968, -14.6508, 0.00e+00),
    ("pain_left_arm", "Pain in left arm", 0.1816, 0.2680, 0.6777, 4.98e-01),
    ("pain_right_arm", "Pain in right arm", 0.1764, 0.3061, 0.5763, 5.64e-01),
    ("nausea", "Nausea", 0.1323, 0.3862, 0.3426, 7.32e-01),
    ("hypoperfusion", "Hypoperfusion", 2.2511, 0.6590, 3.4160, 6.36e-04),
    ("st_elevation", "ST elevation", 5.5556, 0.4404, 12.6150, 0.00e+00),
    ("new_q_waves", "New Q waves", 4.1453, 0.6747, 6.1435, 8.07e-10),
    ("st_depression", "ST depression", 3.4173, 0.2815, 12.1392, 0.00e+00),
    ("t_wave_inversion", "T wave inversion", 1.2030, 0.2635, 4.5649, 5.00e-06),
    ("sweating", "Sweating", 0.2721, 0.2510, 1.0837, 2.79e-01),
], columns=["term", "paper_name", "coef", "se", "z", "p"])
PAPER_HL, PAPER_HL_P, PAPER_AUC, PAPER_ITER = 8.036, 0.430, 0.965, 7


def load(cfg):
    ec = cfg["edinburgh"]
    df = pd.read_csv(common.data_path(cfg, ec["file"]))
    df.columns = list(ec["columns"]) + ["y"]
    n_a = ec["site_a_rows"]
    df["site"] = np.where(np.arange(len(df)) < n_a, "A", "B")
    df["row"] = np.arange(1, len(df) + 1)
    df["split"] = common.split_ids(df, "site", "y", seed=ec.get("seed", 0))
    parts = [(s, df[df.site == s].reset_index(drop=True)) for s in ("A", "B")]
    return df, parts, list(ec["features"])


def reproduction(fa):
    """Paper Table 2 / HL / AUC / iterations next to our values."""
    res, ev = fa["res"], fa["ev"]
    ours = glore.coef_table(res).set_index("term")
    t = PAPER.copy()
    for k in ("coef", "se", "z", "p"):
        t[f"{k}_ours"] = ours.loc[t.term, k].to_numpy()
        t[f"{k}_absdiff"] = (t[k] - t[f"{k}_ours"]).abs()
    t = t.rename(columns={k: f"{k}_paper" for k in ("coef", "se", "z", "p")})
    t["match_4dp"] = (t.coef_absdiff <= 5e-5) & (t.se_absdiff <= 5e-5)
    m = pd.DataFrame([
        ("HL statistic, equal-size deciles (paper Algorithm 1)", PAPER_HL, ev["hl_equal"]),
        ("HL p-value, equal-size deciles", PAPER_HL_P, ev["hl_equal_p"]),
        ("HL statistic, quantile groups (ties kept together)", PAPER_HL, ev["hl_quantile"]),
        ("HL p-value, quantile groups", PAPER_HL_P, ev["hl_quantile_p"]),
        ("AUC (paper Algorithm 2)", PAPER_AUC, ev["auc"]),
        ("Newton-Raphson updates until max|change| < 1e-6", np.nan, res["n_iter"]),
        ("iterations if the final confirming update is not counted (convention, not a test)",
         PAPER_ITER, res["n_iter"] - 1),
    ], columns=["quantity", "paper", "ours"])
    m["absdiff"] = (m.paper - m.ours).abs()
    m["match_reported_precision"] = (m.absdiff <= 5e-4).astype(object)
    m.loc[m.quantity.str.startswith("iterations"), "match_reported_precision"] = np.nan
    return t, m


def hl_variants(y, p, g=10):
    """HL C statistic under different ways of forming the 10 groups. With 9 binary features
    there are only ~150 distinct predictions among 1,253 records, so decile borders cut
    through blocks of tied predictions and the statistic depends on how ties are split;
    the paper does not state its convention. Grouping is done by the server on the
    collected predictions (Algorithm 1), so every variant is computable distributedly."""
    n = len(p)

    def ranks(order):
        r = np.empty(n, int)
        r[order] = np.arange(1, n + 1)
        return r

    up, down = ranks(np.argsort(p, kind="stable")), ranks(np.argsort(-p, kind="stable"))
    rev = ranks(np.argsort(p, kind="stable")[::-1])
    V = [("equal-size deciles, ties in row order (default 'equal')", glore.hl_groups(p, g, "equal")[0]),
         ("decile = ceiling(10 * rank / n), ties in row order", np.ceil(g * up / n).astype(int) - 1),
         ("decile = floor(10 * (rank - 1) / n), ties in row order", np.floor(g * (up - 1) / n).astype(int)),
         ("equal-size deciles, sorted descending", g - np.ceil(g * down / n).astype(int)),
         ("equal-size deciles, ties in reverse row order", g - np.ceil(g * rev / n).astype(int)),
         ("decile = ceiling(10 * average rank / n), ties together",
          np.ceil(g * stats.rankdata(p, method="average") / n).astype(int) - 1)]
    for q, method in ((7, "linear"), (6, "weibull"), (1, "inverted_cdf")):
        br = np.unique(np.quantile(p, np.linspace(0, 1, g + 1), method=method))
        for closed, side in (("right", "left"), ("left", "right")):
            V.append((f"quantile cut-points, R type {q}, {closed}-closed, ties together"
                      + (" (default 'quantile')" if q == 7 and closed == "right" else ""),
                      np.clip(np.searchsorted(br, p, side=side) - 1, 0, len(br) - 2)))
    rows = []
    for name, idx in V:
        k = int(idx.max()) + 1
        h = glore.hl_from_counts(np.bincount(idx, weights=y, minlength=k),
                                 np.bincount(idx, weights=p, minlength=k),
                                 np.bincount(idx, minlength=k).astype(float), g)
        rows.append(dict(grouping=name, groups=h["groups"], hl=h["hl"], df=h["df"], p=h["p"],
                         absdiff_vs_paper_8_036=abs(h["hl"] - PAPER_HL)))
    return pd.DataFrame(rows)


def run(cfg=None, verbose=True):
    cfg = cfg or common.load_config()
    P = lambda sub, fname: common.out(cfg, "edinburgh", sub, fname)
    df, parts, F = load(cfg)

    common.save(df[["site", "row", "y", "split"]], P("0_data", "split_ids.csv"))
    sizes = df.groupby(["site", "split"], sort=False).y.agg(n="size", events="sum").reset_index()
    sizes["event_rate"] = (sizes.events / sizes.n).round(3)
    common.save(sizes, P("0_data", "sites_and_splits.csv"))
    prev = df.groupby("site")[F].mean().T.round(3).reset_index().rename(columns={"index": "feature"})
    common.save(prev, P("0_data", "feature_prevalence_by_site.csv"))

    r = common.standard_run(cfg, "edinburgh", parts, F, "Edinburgh MI", verbose=False)

    # --- 5. the paper's own numbers ------------------------------------------------
    fa = r["paper_fit"]
    t2, m = reproduction(fa)
    common.save(t2, P("5_paper_reproduction", "table2_coefficients.csv"))
    common.save(m, P("5_paper_reproduction", "hl_auc_iterations.csv"))
    X, y = common.pooled(parts, F)
    hv = common.save(hl_variants(y, glore.predict_proba(X, fa["res"]["beta"])),
                     P("5_paper_reproduction", "hl_grouping_variants.csv"))
    common.plot_paths(fa["res"], fa["ref"], ["(Intercept)", "st_elevation", "new_q_waves"],
                      P("5_paper_reproduction", "convergence_paths.png"),
                      "Edinburgh, 2-site GLORE vs centralized LR: convergence paths")
    rep = dict(all_coefficients_and_se_match_4dp=bool(t2.match_4dp.all()),
               max_absdiff_coef_vs_paper=float(t2.coef_absdiff.max()),
               max_absdiff_se_vs_paper=float(t2.se_absdiff.max()),
               hl_grouping_reproducing_8_036=[g for g in ("equal", "quantile")
                                              if abs(fa["ev"][f"hl_{g}"] - PAPER_HL) <= 5e-4] or "none",
               hl_range_over_tie_conventions=[float(hv.hl.min()), float(hv.hl.max())],
               hl_p_range_over_tie_conventions=[float(hv.p.min()), float(hv.p.max())],
               hl_closest_convention=hv.loc[hv.absdiff_vs_paper_8_036.idxmin(), "grouping"],
               auc_ours=fa["ev"]["auc"], iterations_ours=fa["res"]["n_iter"],
               iterations_paper_count=fa["res"]["n_iter"] - 1)
    r["summary"]["paper_reproduction"] = rep
    with open(common.out(cfg, "edinburgh", "summary.json"), "w") as fh:
        json.dump(r["summary"], fh, indent=2, default=common._jsonable)
    if verbose:
        print(json.dumps(r["summary"], indent=2, default=common._jsonable))
    r.update(table2=t2, paper_metrics=m, hl_variants=hv)
    return r


if __name__ == "__main__":
    warnings.simplefilter("default", glore.GloreWarning)
    run()
