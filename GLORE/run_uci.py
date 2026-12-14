import warnings
import numpy as np
import pandas as pd

import common
import glore

RAW = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
       "oldpeak", "slope", "ca", "thal", "num"]
CHEST_PAIN = {1: "cp_typical", 2: "cp_atypical", 3: "cp_nonanginal"}   # reference: 4 asymptomatic


def read_raw(cfg):
    """All four files, one row per patient, with the site name and 1-based row number."""
    uc = cfg["uci"]
    frames = []
    for site, fname in uc["sites"].items():
        d = pd.read_csv(common.data_path(cfg, uc["dir"], fname), header=None, names=RAW,
                        na_values="?")
        for c in uc.get("zero_is_missing", []):          # physiologically impossible zeros
            d.loc[d[c] == 0, c] = np.nan
        frames.append(d.assign(site=site, row=np.arange(1, len(d) + 1)))
    return pd.concat(frames, ignore_index=True)


def missingness(raw, used):
    """% missing per variable and site (zeros already counted as missing where configured)."""
    t = (raw.groupby("site", sort=False)[RAW[:-1]].apply(lambda g: g.isna().mean() * 100)
            .round(1).T.reset_index().rename(columns={"index": "variable"}))
    t.insert(1, "used_in_model", t.variable.isin(used))
    return t


def load(cfg):
    uc = cfg["uci"]
    raw = read_raw(cfg)
    df = raw[["site", "row"]].copy()
    df["y"] = (raw.num > 0).astype(int)
    for c in uc["continuous"] + uc["binary"]:
        df[c] = raw[c]
    for code, name in CHEST_PAIN.items():
        df[name] = (raw.cp == code).astype(float)
    F = uc["continuous"][:1] + uc["binary"][:1] + list(CHEST_PAIN.values()) \
        + uc["continuous"][1:] + uc["binary"][1:]        # age, sex, cp x3, trestbps, thalach, oldpeak, exang
    if uc.get("missing", "impute") == "complete_case":
        df = df.dropna(subset=F).reset_index(drop=True)
    df["split"] = common.split_ids(df, "site", "y", seed=uc.get("seed", 0))
    used = uc["continuous"] + uc["binary"] + ["cp"]
    return raw, df, F, used


def preprocess(df, F, cfg, learn_from):
    """Federated mean imputation + z-scoring of the continuous features.
    learn_from: boolean mask of the rows whose per-site moments are pooled."""
    uc = cfg["uci"]
    sites = list(uc["sites"])
    learn = [df[learn_from & (df.site == s)] for s in sites]
    tf, moments = common.federated_prep(learn, cols_impute=F, cols_standardise=uc["continuous"])
    t = tf(df)
    return [(s, t[t.site == s].reset_index(drop=True)) for s in sites], moments


def run(cfg=None, verbose=True):
    cfg = cfg or common.load_config()
    P = lambda sub, fname: common.out(cfg, "uci", sub, fname)
    raw, df, F, used = load(cfg)

    # 0_data: what went in
    common.save(missingness(raw, used), P("0_data", "missingness_by_site.csv"))
    common.save(df[["site", "row", "y", "split"]], P("0_data", "split_ids.csv"))
    sizes = (df.groupby(["site", "split"], sort=False).y.agg(n="size", events="sum")
               .reset_index())
    sizes["event_rate"] = (sizes.events / sizes.n).round(3)
    common.save(sizes, P("0_data", "sites_and_splits.csv"))

    parts, moments = preprocess(df, F, cfg, learn_from=(df.split == "train"))
    common.save(moments, P("0_data", "preprocessing_train.csv"))
    paper_parts, _ = preprocess(df, F, cfg, learn_from=np.ones(len(df), bool))

    return common.standard_run(cfg, "uci", parts, F, "UCI Heart Disease", verbose=verbose,
                               extra=dict(paper_parts=paper_parts))


if __name__ == "__main__":
    warnings.simplefilter("default", glore.GloreWarning)
    run()
