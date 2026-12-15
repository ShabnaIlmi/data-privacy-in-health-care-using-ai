"""Reproduce the ARX paper's methods on the group's cleaned eICU demo data.

    python ARX/run_arx_eicu.py --data path/to/pfohl/data_demo --out ARX/results

Steps
  1. load the data, assign attribute types, build hierarchies (saved in ARX's CSV format)
  2. anonymize with every privacy model in CONFIGS (globally-optimal full-domain
     generalization + tuple suppression, optimum by non-uniform entropy, as in Figure 8)
  3. per configuration: information loss (paper's metrics), re-identification and
     attribute-disclosure risk, downstream model utility for mortality and prolonged LOS
  4. scalability experiment in the style of Figure 9
  5. tables and figures in --out
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arx_eicu import eicu  # noqa: E402
from arx_eicu.anonymizer import ARXAnonymizer, ARXConfiguration  # noqa: E402
from arx_eicu.criteria import (DistinctLDiversity, DPresence, EntropyLDiversity,  # noqa: E402
                               EqualDistanceTCloseness, HierarchicalDistanceTCloseness, KAnonymity,
                               RecursiveCLDiversity)
from arx_eicu.risk import attribute_disclosure, prosecutor_risk  # noqa: E402
from arx_eicu.utility import evaluate  # noqa: E402

S = eicu.SENSITIVE


def configs(sh, sens_values):
    """name -> (criteria factory, suppression limit, uses research subset)."""
    hier = lambda t: HierarchicalDistanceTCloseness(t, sh, sens_values)
    c = {
        # the four privacy models of the paper's scalability experiment (Figure 9)
        "5-anonymity": (lambda: [KAnonymity(5)], 0.0, False),
        "recursive-(5,4)-diversity": (lambda: [RecursiveCLDiversity(5, 4)], 0.05, False),
        "0.2-closeness": (lambda: [EqualDistanceTCloseness(0.2)], 0.0, False),
        "(0.05,0.15)-presence": (lambda: [DPresence(0.05, 0.15)], 0.05, True),
        # the API example of Figure 8: 5-anonymity + 0.6-closeness (hierarchical EMD), no suppression
        "fig8: 5-anonymity + 0.6-closeness (hier.)": (lambda: [KAnonymity(5), hier(0.6)], 0.0, False),
    }
    for k in (2, 5, 10, 20, 50):           # k sweep with and without suppression
        for sup in (0.0, 0.05):
            c.setdefault(f"{k}-anonymity" + (", 5% supp." if sup else ""), (lambda k=k: [KAnonymity(k)], sup, False))
    c["5-anonymity + distinct-3-diversity, 5% supp."] = (lambda: [KAnonymity(5), DistinctLDiversity(3)], 0.05, False)
    c["5-anonymity + entropy-3-diversity, 5% supp."] = (lambda: [KAnonymity(5), EntropyLDiversity(3)], 0.05, False)
    for t in (0.1, 0.2, 0.3):
        c[f"5-anonymity + {t}-closeness (equal), 5% supp."] = (lambda t=t: [KAnonymity(5), EqualDistanceTCloseness(t)], 0.05, False)
        c[f"5-anonymity + {t}-closeness (hier.), 5% supp."] = (lambda t=t: [KAnonymity(5), hier(t)], 0.05, False)
    return c


def safe(name: str) -> str:
    """File name that is valid on Windows, macOS and Linux."""
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", name).strip("_.")


def clinical_uniqueness(release: pd.DataFrame, qis: list[str], row_keys: np.ndarray) -> float:
    """Share of records unique on generalized QIs + the full (unchanged) clinical feature vector."""
    k = release[qis].astype(str).agg("|".join, axis=1) + "#" + pd.Series(row_keys)
    if "_suppressed" in release:
        k = k[~release["_suppressed"].to_numpy()]
    return float((k.map(k.value_counts()) == 1).sum() / len(release))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with cohort.csv, features.npz, vocab.json")
    ap.add_argument("--out", default="ARX/results")
    ap.add_argument("--metric", default="nue", choices=["nue", "precision", "height", "dm", "dm_star", "aecs"])
    ap.add_argument("--repeats", type=int, default=3, help="timing repeats in the scalability experiment")
    ap.add_argument("--skip-scalability", action="store_true")
    ap.add_argument("--save-releases", action="store_true", help="write anonymized tables (not for git)")
    a = ap.parse_args()
    out = Path(a.out)
    for sub in ("hierarchies", "lattices", "figures", "predictions", "releases"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1. data
    ds = eicu.load(a.data)
    t = ds.table
    qis = eicu.QIS
    hier = eicu.build_hierarchies(t)
    sh = eicu.sensitive_hierarchy(t)
    for q, h in {**hier, S: sh}.items():
        h.save_arx_csv(str(out / "hierarchies" / f"{q}.csv"))
    # stable hash of every admission's clinical feature row (for the uniqueness analysis)
    X = ds.X.tocsr()
    row_keys = np.array([hashlib.md5(X.indices[X.indptr[i]:X.indptr[i + 1]].tobytes()).hexdigest()
                         for i in range(X.shape[0])])
    profile = dict(
        admissions=len(t), patients_note="cohort.csv has repeat admissions of the same patient",
        hospitals=int(t.hospitalid.nunique()), split=t.split.value_counts().to_dict(),
        outcome_rate={task: float(t[task].mean()) for task in eicu.TASKS},
        clinical_features=int(ds.X.shape[1]),
        qi_distinct={q: int(t[q].nunique()) for q in qis},
        hierarchy_levels={q: hier[q].height for q in qis},
        search_space=int(np.prod([hier[q].height for q in qis])),
        sensitive_distribution=t[S].value_counts().to_dict(),
        python=platform.python_version(), machine=platform.machine(),
    )
    (out / "data_profile.json").write_text(json.dumps(profile, indent=2))
    print(json.dumps(profile, indent=2))

    test_subset = (t.split == "test").to_numpy()   # research subset for delta-presence
    anon = ARXAnonymizer(t, qis, hier, sensitive=S, sensitive_hierarchy=sh)
    anon_sub = ARXAnonymizer(t, qis, hier, sensitive=S, sensitive_hierarchy=sh, subset=test_subset)
    top = tuple(h - 1 for h in anon.heights)
    top_loss = anon._evaluate(top, ARXConfiguration([])).loss

    # ------------------------------------------------------------------ 2.+3. configurations
    rows, util, preds = [], [], []
    model_qis = [q for q in qis if q != "hospitalid"]   # Pfohl's features have no hospital column

    def utility(release, name):
        for task in eicu.TASKS:
            for feat, Xc in (("QIs + clinical", ds.X), ("QIs only", None)):
                r, p = evaluate(release, Xc, task, model_qis, t.hospitalid, name)
                r["features"] = feat
                util.append(r)
                if feat == "QIs + clinical":
                    preds.append(p)

    orig = t.copy()
    orig["_suppressed"] = False
    base = dict(config="original (no anonymization)", **{f"level_{q}": 0 for q in qis},
                suppressed=0, classes=int(orig.groupby(qis).ngroups),
                min_class=int(orig.groupby(qis).size().min()),
                **prosecutor_risk(orig, qis), **attribute_disclosure(orig, qis, S),
                unique_with_clinical=clinical_uniqueness(orig, qis, row_keys))
    rows.append(base)
    utility(orig, "original")

    for name, (mk, sup, use_sub) in configs(sh, anon.sens_values).items():
        an = anon_sub if use_sub else anon
        cfg = ARXConfiguration(mk(), max_outliers=sup, metric=a.metric)
        res = an.anonymize(cfg)
        lat = res.lattice()
        lat.to_csv(out / "lattices" / f"{safe(name)}.csv", index=False)
        r = dict(config=name, criteria=cfg.label(), monotonic=cfg.monotonic, transformations=len(res.nodes),
                 anonymous_transformations=int(lat.anonymous.sum()), checked=res.n_checked,
                 seconds=round(res.seconds, 3))
        if res.optimum is None:
            r["note"] = "no anonymous transformation"
            rows.append(r)
            print(f"{name:55s} no solution")
            continue
        o = res.optimum
        rel = res.get_output()
        r.update({f"level_{q}": l for q, l in zip(qis, o.levels)}, suppressed=o.suppressed,
                 suppressed_pct=o.suppressed / an.n_sub, classes=o.classes, min_class=o.min_class)
        for m, v in o.loss.items():
            r[f"loss_{m}"] = v
            r[f"loss_{m}_norm"] = v / top_loss[m] if top_loss[m] else np.nan
        r.update(prosecutor_risk(rel, qis), **attribute_disclosure(rel, qis, S),
                 unique_with_clinical=clinical_uniqueness(rel, qis, row_keys[an.subset]))
        rows.append(r)
        print(f"{name:55s} levels={o.levels} supp={o.suppressed:4d} classes={o.classes:4d} "
              f"NUE={r['loss_nue_norm']:.3f} maxrisk={r['max_risk']:.3f} t={res.seconds:.2f}s")
        if a.save_releases:
            rel.to_csv(out / "releases" / f"{safe(name)}.csv", index=False)
        if not use_sub:   # the delta-presence release only holds the test admissions
            utility(rel.drop(columns=["_suppressed", "_class"]), name)

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "arx_configurations.csv", index=False)
    u = pd.DataFrame(util)
    ref = u[u.method == "original"].set_index(["task", "features"]).test_auroc
    u["delta_auroc_vs_original"] = u.apply(lambda x: x.test_auroc - ref[(x.task, x.features)], axis=1)
    u.to_csv(out / "arx_utility.csv", index=False)
    pd.concat(preds).to_csv(out / "predictions" / "arx_test_predictions.csv", index=False)

    # ------------------------------------------------------------------ 4. scalability (Figure 9)
    if not a.skip_scalability:
        scal_q, scal_n = [], []
        for nq in range(1, len(qis) + 1):
            sq = qis[:nq]
            an = ARXAnonymizer(t, sq, hier, sensitive=S, sensitive_hierarchy=sh)
            for lab, mk, sup in (("5-anonymity (0% supp., monotonic)", lambda: [KAnonymity(5)], 0.0),
                                 ("recursive-(5,4)-diversity (5% supp., non-monotonic)",
                                  lambda: [RecursiveCLDiversity(5, 4)], 0.05)):
                times = []
                for _ in range(a.repeats):
                    res = an.anonymize(ARXConfiguration(mk(), sup, a.metric, compute_all=False))
                    times.append(res.seconds)
                n_tr = len(res.nodes)
                scal_q.append(dict(config=lab, qis=nq, transformations=n_tr, checked=res.n_checked,
                                   seconds=float(np.median(times)),
                                   norm_ms=1000 * float(np.median(times)) / (n_tr * nq)))
        rng = np.random.default_rng(0)
        for factor in (1, 2, 4, 8, 16):
            ix = np.arange(len(t)) if factor == 1 else rng.integers(0, len(t), len(t) * factor)
            big = t.iloc[ix].reset_index(drop=True)
            sub = rng.random(len(big)) < 0.10
            for lab, mk, sup, use_sub in (("0.2-closeness (0% supp., monotonic)", lambda: [EqualDistanceTCloseness(0.2)], 0.0, False),
                                          ("(0.05,0.15)-presence (5% supp., non-monotonic)", lambda: [DPresence(0.05, 0.15)], 0.05, True)):
                an = ARXAnonymizer(big, qis, hier, sensitive=S, sensitive_hierarchy=sh,
                                   subset=sub if use_sub else None)
                times = []
                for _ in range(a.repeats):
                    res = an.anonymize(ARXConfiguration(mk(), sup, a.metric, compute_all=False))
                    times.append(res.seconds)
                scal_n.append(dict(config=lab, records=len(big), seconds=float(np.median(times)),
                                   checked=res.n_checked, transformations=len(res.nodes)))
        pd.DataFrame(scal_q).to_csv(out / "scalability_qis.csv", index=False)
        pd.DataFrame(scal_n).to_csv(out / "scalability_records.csv", index=False)

    # ------------------------------------------------------------------ 5. figures
    from plots import make_figures
    make_figures(out)
    print(f"\nresults in {out}")


if __name__ == "__main__":
    main()
