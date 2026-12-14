#!/usr/bin/env python3
"""
Cohort + feature extraction for the reproduction of

    Pfohl, Dai & Heller (2019). "Federated and Differentially Private Learning
    for Electronic Health Records". ML4H @ NeurIPS 2019. arXiv:1911.05861

What the paper specifies (Section 2, "Methods"), and how it is implemented here:

  * Unit of analysis: a hospital admission (eICU `patienthealthsystemstayid`).
  * Inclusion: admissions lasting at least 24 hours; prediction made at 24 h.
  * Labels:
      - mortality      = patient dies during the rest of the hospital admission
                         (`hospitaldischargestatus == 'Expired'`)
      - prolonged_los  = hospital admission lasts longer than 7 days
  * Features (all binary, = 1 if observed anywhere in the admission before 24 h):
      lab orders, lab results (binned into 3 bins), medication orders,
      diagnoses, active treatments, age at admission (4 bins), gender,
      ethnicity, unit type, admission source.
  * Split: by hospital, then by patient 80/10/10 into train/val/test,
    so no patient is in two partitions of the same hospital.
  * Hospital selection: keep hospitals with > 1,000 admissions in their
    training split (31 hospitals, 65,509 admissions on full eICU).

Details the paper does NOT give (marked ASSUMPTION below, all configurable):
  * bin boundaries for labs and age -> tertiles / quartiles of the training data
  * vocabulary cut-off -> keep every feature seen in >= --min-count training admissions
  * which unit stay supplies unit type / admission source -> the first unit stay
  * random seed of the split

Outputs (in --out):
  features.npz   scipy CSR matrix, one row per admission, binary float32
  cohort.csv     row index -> admission id, hospital, patient, split, labels
  vocab.json     column index -> feature name
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

DAY = 24 * 60  # eICU offsets are in minutes


def _path(src, name):
    for ext in (".csv.gz", ".csv"):
        p = os.path.join(src, name + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name}.csv(.gz) not found in {src}")


def load_cohort(src, seed, min_train_adm, client_by="hospital"):
    cols = ["patientunitstayid", "patienthealthsystemstayid", "uniquepid",
            "hospitalid", "gender", "age", "ethnicity", "unittype",
            "hospitaladmitsource", "hospitaladmitoffset",
            "hospitaldischargeoffset", "hospitaldischargestatus",
            "unitvisitnumber"]
    pt = pd.read_csv(_path(src, "patient"), usecols=cols, low_memory=False)

    # Map every unit stay to its hospital admission and the minute offset
    # (relative to that unit stay) at which the hospital admission started.
    stay_map = pt[["patientunitstayid", "patienthealthsystemstayid",
                   "hospitaladmitoffset"]].rename(
        columns={"patienthealthsystemstayid": "adm"})

    # ASSUMPTION: admission-level attributes come from the first unit stay.
    first = (pt.sort_values(["patienthealthsystemstayid", "unitvisitnumber",
                             "hospitaladmitoffset"],
                            ascending=[True, True, False])
               .drop_duplicates("patienthealthsystemstayid"))
    first = first.dropna(subset=["hospitaldischargeoffset",
                                 "hospitaldischargestatus"])
    first = first[first.hospitaldischargestatus.isin(["Alive", "Expired"])]

    los_min = first.hospitaldischargeoffset - first.hospitaladmitoffset
    co = pd.DataFrame({
        "adm": first.patienthealthsystemstayid.values,
        "uniquepid": first.uniquepid.values,
        "hospitalid": first.hospitalid.values,
        "los_min": los_min.values,
        "mortality": (first.hospitaldischargestatus == "Expired").astype(int).values,
        "gender": first.gender.fillna("missing").values,
        "ethnicity": first.ethnicity.fillna("missing").values,
        "unittype": first.unittype.fillna("missing").values,
        "admitsource": first.hospitaladmitsource.fillna("missing").values,
        "age": pd.to_numeric(first.age.replace({"> 89": "90"}),
                             errors="coerce").values,
    })
    # Inclusion: admission lasts at least 24 hours.
    co = co[co.los_min >= DAY].reset_index(drop=True)
    co["prolonged_los"] = (co.los_min > 7 * DAY).astype(int)

    # Clients. Paper: one client per hospital. The eICU demo has 186 hospitals with
    # at most 26 admissions each, too small to train or test on, so
    # --client-by region merges hospitals into US-region clients (hospital table).
    # The column keeps the name "hospitalid" so pfohl_fl_dp.py works unchanged.
    if client_by == "region":
        hosp = pd.read_csv(_path(src, "hospital"), usecols=["hospitalid", "region"])
        region = co.hospitalid.map(hosp.set_index("hospitalid").region).fillna("Unknown")
        names = sorted(region.unique())
        co["hospitalid"] = region.map({r: i + 1 for i, r in enumerate(names)})
        print("clients:", {i + 1: r for i, r in enumerate(names)})

    # Split by hospital, then by patient 80/10/10.
    rng = np.random.default_rng(seed)
    split = {}
    for _, g in co.groupby("hospitalid"):
        pids = rng.permutation(np.sort(g.uniquepid.astype(str).unique()))
        n = len(pids)
        n_tr, n_va = int(round(0.8 * n)), int(round(0.1 * n))
        for i, p in enumerate(pids):
            split[(g.hospitalid.iloc[0], p)] = ("train" if i < n_tr else
                                                "val" if i < n_tr + n_va else
                                                "test")
    co["split"] = [split[(h, str(p))] for h, p in zip(co.hospitalid, co.uniquepid)]

    # Hospital selection: > min_train_adm admissions in the training split.
    n_train = co[co.split == "train"].groupby("hospitalid").size()
    keep = n_train[n_train > min_train_adm].index
    co = co[co.hospitalid.isin(keep)].reset_index(drop=True)
    stay_map = stay_map[stay_map.adm.isin(co.adm)]
    return co, stay_map


def read_events(src, table, offset_col, value_cols, stay_map, chunksize=2_000_000,
                extra_filter=None):
    """Return events recorded before 24 h into the hospital admission."""
    usecols = ["patientunitstayid", offset_col] + value_cols
    out = []
    for ch in pd.read_csv(_path(src, table), usecols=usecols, chunksize=chunksize,
                          low_memory=False):
        if extra_filter is not None:
            ch = extra_filter(ch)
        ch = ch.merge(stay_map, on="patientunitstayid", how="inner")
        # minutes since hospital admission
        t = ch[offset_col] - ch.hospitaladmitoffset
        ch = ch[t < DAY]
        out.append(ch[["adm"] + value_cols])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["adm"] + value_cols)


def build(src, out, seed=0, min_train_adm=1000, min_count=1, client_by="hospital"):
    os.makedirs(out, exist_ok=True)
    co, stay_map = load_cohort(src, seed, min_train_adm, client_by)
    if co.empty:
        raise SystemExit("No hospital passes --min-train-admissions; lower it "
                         "(the eICU demo needs a much smaller value).")
    train_adm = set(co.adm[co.split == "train"])
    pairs = []  # (adm, feature name)

    # --- labs: order (lab name) and result (lab name + tertile) ---------------
    lab = read_events(src, "lab", "labresultoffset", ["labname", "labresult"], stay_map)
    lab = lab.dropna(subset=["labname"])
    pairs.append(pd.DataFrame({"adm": lab.adm, "f": "lab_order=" + lab.labname}))
    lab["labresult"] = pd.to_numeric(lab.labresult, errors="coerce")
    lv = lab.dropna(subset=["labresult"])
    # ASSUMPTION: 3 bins = per-lab tertiles computed on training admissions.
    q = (lv[lv.adm.isin(train_adm)].groupby("labname").labresult
           .quantile([1 / 3, 2 / 3]).unstack())
    q.columns = ["q1", "q2"]
    lv = lv.merge(q, left_on="labname", right_index=True, how="inner")
    b = (lv.labresult > lv.q1).astype(int) + (lv.labresult > lv.q2).astype(int)
    pairs.append(pd.DataFrame({"adm": lv.adm,
                               "f": "lab_result=" + lv.labname + "_bin" + b.astype(str)}))

    # --- medication orders (cancelled orders excluded) ------------------------
    med = read_events(src, "medication", "drugorderoffset",
                      ["drugname", "drugordercancelled"], stay_map)
    med = med[(med.drugordercancelled.fillna("No") != "Yes")].dropna(subset=["drugname"])
    pairs.append(pd.DataFrame({"adm": med.adm, "f": "med=" + med.drugname.str.strip()}))

    # --- diagnoses ------------------------------------------------------------
    dx = read_events(src, "diagnosis", "diagnosisoffset", ["diagnosisstring"], stay_map)
    dx = dx.dropna(subset=["diagnosisstring"])
    pairs.append(pd.DataFrame({"adm": dx.adm, "f": "dx=" + dx.diagnosisstring}))

    # --- active treatments ----------------------------------------------------
    tx = read_events(src, "treatment", "treatmentoffset", ["treatmentstring"], stay_map)
    tx = tx.dropna(subset=["treatmentstring"])
    pairs.append(pd.DataFrame({"adm": tx.adm, "f": "tx=" + tx.treatmentstring}))

    # --- demographics / admission context -------------------------------------
    # ASSUMPTION: 4 age bins = quartiles of training ages (missing age = own bin).
    edges = np.nanquantile(co.age[co.split == "train"], [0.25, 0.5, 0.75])
    age_bin = np.where(co.age.isna(), "missing",
                       np.searchsorted(edges, co.age.fillna(0), side="right").astype(str))
    for name, vals in [("age_bin", age_bin), ("gender", co.gender),
                       ("ethnicity", co.ethnicity), ("unittype", co.unittype),
                       ("admitsource", co.admitsource)]:
        pairs.append(pd.DataFrame({"adm": co.adm, "f": name + "=" + pd.Series(vals).astype(str).values}))

    ev = pd.concat(pairs, ignore_index=True).drop_duplicates()

    # Vocabulary from training admissions only.
    cnt = ev[ev.adm.isin(train_adm)].groupby("f").size()
    vocab = sorted(cnt[cnt >= min_count].index)
    fidx = {f: i for i, f in enumerate(vocab)}
    ridx = {a: i for i, a in enumerate(co.adm)}
    ev = ev[ev.f.isin(fidx)]
    rows = ev.adm.map(ridx).to_numpy()
    cols = ev.f.map(fidx).to_numpy()
    X = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                      shape=(len(co), len(vocab)))
    X.data[:] = 1.0  # binary

    sp.save_npz(os.path.join(out, "features.npz"), X)
    co[["adm", "uniquepid", "hospitalid", "split", "mortality", "prolonged_los"]] \
        .to_csv(os.path.join(out, "cohort.csv"), index=False)
    with open(os.path.join(out, "vocab.json"), "w") as fh:
        json.dump(vocab, fh)

    print(f"admissions: {len(co):,}  hospitals: {co.hospitalid.nunique()}  "
          f"features: {len(vocab):,}")
    print(f"mortality: {co.mortality.mean():.1%}  prolonged LOS: {co.prolonged_los.mean():.1%}")
    print(co.groupby("split").size().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eicu", required=True, help="folder with the eICU csv(.gz) tables")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-train-admissions", type=int, default=1000,
                    help="paper: 1000. The eICU demo has no hospital this large; try 50.")
    ap.add_argument("--min-count", type=int, default=1,
                    help="drop features seen in fewer training admissions (paper: not stated)")
    ap.add_argument("--client-by", choices=["hospital", "region"], default="hospital",
                    help="hospital = paper's setup; region = merge hospitals by US region "
                         "(needed for the eICU demo)")
    a = ap.parse_args()
    build(a.eicu, a.out, a.seed, a.min_train_admissions, a.min_count, a.client_by)
