"""
GLORE on the group's shared eICU setup with the outcome PROLONGED STAY > 7 DAYS
(the comparison table of the five implementations), independent of run_eicu.py
(mortality) and run_eicu_all_features.py, whose results are left untouched.

Same data as every other method in the comparison: data/eicu/ (same admissions, 5 region
sites, train/val/test split); only the label differs: cohort.csv column `prolonged_los`.

Two GLORE variants:
  results/eicu_los/               plain GLORE (as in the paper), the 17 features of config.yaml
  results/eicu_los_all_features/  all 3,539 shared columns; plain GLORE cannot fit more
                                  columns than events, so the server adds a ridge penalty
                                  (GLORE extension, not in the paper), lambda chosen by the
                                  highest pooled validation AUROC (as the group's central LR)

    python run_eicu_prolonged_los.py          (about 12 minutes, mostly the all-features run)
"""
import json
import warnings

import pandas as pd

import common
import glore
from run_eicu import TEST_SIZE, load
from run_eicu_all_features import load_all

LABEL = "prolonged_los"
NAME_17 = "eicu_los"
NAME_ALL = "eicu_los_all_features"


def config():
    cfg = common.load_config()
    cfg["eicu"] = dict(cfg["eicu"], label=LABEL)      # only the outcome changes
    return cfg


def check_split(parts):
    assert sum((d.split == "test").sum() for _, d in parts) == TEST_SIZE


def run_17(cfg):
    parts, F = load(cfg)
    check_split(parts)
    return common.standard_run(cfg, NAME_17, parts, F, "eICU demo, prolonged stay > 7 days",
                               verbose=False)


def run_all_features(cfg):
    grid = cfg["eicu"]["all_features"]["penalty_grid"]
    parts, F = load_all(cfg)
    check_split(parts)
    by = lambda s: [(n, d[d.split == s].reset_index(drop=True)) for n, d in parts]
    tr, va = by("train"), by("val")

    lam, sel = common.select_penalty(tr, va, F, grid)
    common.save(sel, common.out(cfg, NAME_ALL, "0_data", "penalty_selection.csv"))
    loc, loc_sel = common.select_local_penalties(tr, va, F, grid)
    common.save(loc_sel, common.out(cfg, NAME_ALL, "0_data", "local_penalty_selection.csv"))

    r = common.standard_run(cfg, NAME_ALL, parts, F,
                            "eICU demo, prolonged stay > 7 days, all features (ridge GLORE)",
                            verbose=False, penalty=lam, local_penalties=loc)
    r["summary"]["penalty_selection"] = dict(
        grid=list(grid), chosen=lam, rule="max pooled validation AUROC (distributed AUC)",
        local_chosen=loc, local_rule="per site, max own validation AUROC")
    with open(common.out(cfg, NAME_ALL, "summary.json"), "w") as fh:
        json.dump(r["summary"], fh, indent=2, default=common._jsonable)
    return r


def table_row(name, summary):
    pt = summary["comparison_mode"]["pooled_test"]
    return dict(variant=name, label=LABEL,
                n_features=summary["n_features"],
                ridge_lambda=summary.get("penalty_selection", {}).get("chosen", 0),
                test_auroc=pt["glore_auroc"], test_auroc_lo=pt["glore_auroc_lo"],
                test_auroc_hi=pt["glore_auroc_hi"], test_auprc=pt["glore_auprc"],
                mia_auc=summary["membership_inference"]["attack_auc"], epsilon="none",
                max_absdiff_beta_vs_central=summary["paper_mode"]["max_absdiff_beta_central"])


if __name__ == "__main__":
    warnings.simplefilter("default", glore.GloreWarning)
    cfg = config()
    print(f"[1/2] 17 features, plain GLORE -> results/{NAME_17}/", flush=True)
    r17 = run_17(cfg)
    print(f"[2/2] all features, ridge GLORE -> results/{NAME_ALL}/ (about 12 minutes)",
          flush=True)
    rall = run_all_features(cfg)
    rows = pd.DataFrame([table_row(NAME_17, r17["summary"]),
                         table_row(NAME_ALL, rall["summary"])])
    common.save(rows, common.out(cfg, NAME_ALL, "comparison_table_row.csv"))
    print(rows.to_string(index=False))
