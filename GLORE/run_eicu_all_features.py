"""
Part 1b - GLORE on the eICU-CRD Demo with ALL shared feature columns (3,539).

Separate from run_eicu.py (17-feature run) and NOT part of run_all.py (about 12 minutes).

Data:    data/eicu/   (same shared cohort, split and label as run_eicu.py)
Results: results/eicu_all_features/

    python run_eicu_all_features.py

Plain GLORE cannot fit more columns than events (singular Hessian), so this run adds a
ridge penalty on the server (GLORE extension, not in the paper; config.yaml
eicu.all_features.penalty_grid). lambda: highest pooled validation AUROC (as the group's
central model); local baselines: each site's own best lambda on its validation split.
"""
import json
import warnings

import pandas as pd
import scipy.sparse as sp

import common
import glore
from run_eicu import TEST_SIZE

NAME = "eicu_all_features"


def load_all(cfg):
    """Same admissions, sites, split and label as run_eicu.load(), but every column of the
    shared features.npz (named f0000.. ; f<i> = vocab.json[i])."""
    ec = cfg["eicu"]
    d = lambda f: common.data_path(cfg, ec["dir"], f)
    X = sp.load_npz(d("features.npz")).toarray()
    co = pd.read_csv(d("cohort.csv"))
    F = [f"f{i:04d}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=F)
    df["y"] = co[ec["label"]].astype(int)
    df["split"] = co["split"]
    df["site"] = "region" + co["hospitalid"].astype(str)
    parts = [(n, g.reset_index(drop=True)) for n, g in df.groupby("site", sort=True)]
    return parts, F


def run(cfg=None, verbose=True):
    cfg = cfg or common.load_config()
    grid = cfg["eicu"]["all_features"]["penalty_grid"]
    parts, F = load_all(cfg)
    assert sum((d.split == "test").sum() for _, d in parts) == TEST_SIZE
    by = lambda s: [(n, d[d.split == s].reset_index(drop=True)) for n, d in parts]
    tr, va = by("train"), by("val")

    lam, sel = common.select_penalty(tr, va, F, grid)
    common.save(sel, common.out(cfg, NAME, "0_data", "penalty_selection.csv"))
    loc, loc_sel = common.select_local_penalties(tr, va, F, grid)
    common.save(loc_sel, common.out(cfg, NAME, "0_data", "local_penalty_selection.csv"))
    with open(common.data_path(cfg, cfg["eicu"]["dir"], "vocab.json")) as fh:
        vocab = json.load(fh)
    common.save(pd.DataFrame(dict(column=F, vocab=vocab)),
                common.out(cfg, NAME, "0_data", "columns.csv"))

    r = common.standard_run(cfg, NAME, parts, F, "eICU demo, all features (ridge GLORE)",
                            verbose=False, penalty=lam, local_penalties=loc)
    r["summary"]["penalty_selection"] = dict(
        grid=list(grid), chosen=lam, rule="max pooled validation AUROC (distributed AUC)",
        local_chosen=loc, local_rule="per site, max own validation AUROC")
    with open(common.out(cfg, NAME, "summary.json"), "w") as fh:
        json.dump(r["summary"], fh, indent=2, default=common._jsonable)
    if verbose:
        print(json.dumps(r["summary"], indent=2, default=common._jsonable))
    return r


if __name__ == "__main__":
    warnings.simplefilter("default", glore.GloreWarning)
    print("eICU all features (ridge GLORE) -> results/eicu_all_features/  (about 12 minutes)",
          flush=True)
    run()
