#!/usr/bin/env python3
"""
Membership-inference attack (loss-threshold attack, Yeom et al., CSF 2018),
shared by all five methods in the group comparison.

Idea: a model usually has lower loss on patients it was trained on (members)
than on patients it never saw (non-members). The attacker scores every patient
by -loss and tries to tell members from non-members.

Reported per method:
  attack_auc        AUROC of telling members from non-members (0.5 = no leakage)
  attack_advantage  max over thresholds of TPR - FPR (0 = no leakage)

Members are subsampled to the same number as non-members (seeded), so
attack_auc is not affected by the train/test size ratio.

Input, either:
  1. a *_test_predictions.npz from pfohl_fl_dp.py (one row per experiment), or
  2. any .npz with four arrays: p_train, y_train, p_test, y_test
     (predicted probabilities and 0/1 labels). Other methods in the group
     can save their predictions in this format.

Usage:
  python mia.py results_demo_los/prolonged_los_lr_test_predictions.npz
  python mia.py other_method_preds.npz --name GLORE
  python mia.py a.npz b.npz --out mia_results.csv
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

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


def from_npz(path, name=None, seed=0):
    z = np.load(path)
    keys = set(z.files)
    if {"p_train", "y_train", "p_test", "y_test"} <= keys:
        r = attack(z["p_train"], z["y_train"], z["p_test"], z["y_test"], seed)
        return [dict(file=path, method=name or os.path.basename(path), **r)]
    # pfohl_fl_dp.py format: <exp>_<hid>, <exp>_<hid>_train, y_<hid>, ytrain_<hid>
    rows = []
    exps = sorted({m.group(1) for k in keys
                   if (m := re.fullmatch(r"(.+)_(\d+)_train", k))})
    if not exps:
        raise SystemExit(f"{path}: no training predictions found. Rerun pfohl_fl_dp.py "
                         "(the updated version saves them).")
    for e in exps:
        hids = sorted(int(re.fullmatch(rf"{re.escape(e)}_(\d+)_train", k).group(1))
                      for k in keys if re.fullmatch(rf"{re.escape(e)}_(\d+)_train", k))
        p_tr = np.concatenate([z[f"{e}_{h}_train"] for h in hids])
        y_tr = np.concatenate([z[f"ytrain_{h}"] for h in hids])
        p_te = np.concatenate([z[f"{e}_{h}"] for h in hids])
        y_te = np.concatenate([z[f"y_{h}"] for h in hids])
        rows.append(dict(file=path, method=e, **attack(p_tr, y_tr, p_te, y_te, seed)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--name", help="method name for a p_train/y_train/p_test/y_test file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="mia_results.csv")
    a = ap.parse_args()
    rows = [r for f in a.files for r in from_npz(f, a.name, a.seed)]
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))
    print(f"\nsaved {a.out}  (Attack AUROC near 0.5 indicates near-random discrimination for the evaluated attack, not proof of zero privacy leakage.")