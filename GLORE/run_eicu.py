import json
import warnings

import pandas as pd
import scipy.sparse as sp

import common
import glore

TEST_SIZE = 197          # the shared test split, unchanged


def load(cfg):
    """Shared admissions, 5 US-region sites, train/val/test split and mortality label;
    keeps the fixed feature subset listed in config.yaml (eicu.features)."""
    ec = cfg["eicu"]
    d = lambda f: common.data_path(cfg, ec["dir"], f)
    X = sp.load_npz(d("features.npz")).tocsc()
    with open(d("vocab.json")) as fh:
        vocab = {v: i for i, v in enumerate(json.load(fh))}
    co = pd.read_csv(d("cohort.csv"))
    feats = dict(ec["features"])
    unknown = [v for v in feats.values() if v not in vocab]
    if unknown:
        raise KeyError(f"features not in vocab.json: {unknown}")
    df = pd.DataFrame(X[:, [vocab[v] for v in feats.values()]].toarray(), columns=list(feats))
    df["y"] = co[ec["label"]].astype(int)
    df["split"] = co["split"]
    df["adm"] = co["adm"]
    df["site"] = "region" + co["hospitalid"].astype(str)
    parts = [(n, g.reset_index(drop=True)) for n, g in df.groupby("site", sort=True)]
    return parts, list(feats)


def run(cfg=None, verbose=True):
    cfg = cfg or common.load_config()
    parts, F = load(cfg)
    assert sum((d.split == "test").sum() for _, d in parts) == TEST_SIZE
    return common.standard_run(cfg, "eicu", parts, F, "eICU demo", verbose=verbose)


if __name__ == "__main__":
    warnings.simplefilter("default", glore.GloreWarning)
    run()
