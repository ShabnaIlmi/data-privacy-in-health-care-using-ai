"""eICU set-up: loading the group's cleaned dataset, attribute types and hierarchies.

Input is the cleaned eICU demo extract the group shared (``pfohl/data_demo``), built by
``Pfohl/preprocess_eicu.py`` on branch mathu-Pfohl2019:

  cohort.csv     adm, uniquepid, hospitalid, split (train/val/test), mortality, prolonged_los
  features.npz   sparse binary matrix, one row per admission (3,539 columns on the demo)
  vocab.json     column names, "<block>=<value>"

The demographic blocks are one-hot (age_bin, gender, ethnicity, unittype, admitsource);
we turn them back into categorical columns so that they can be generalized.

Attribute types (paper, Background and Terminology; Figure 4):

  identifying        removed      uniquepid, adm (adm is kept only as an internal row key)
  quasi-identifying  generalized  age_bin, gender, ethnicity, unittype, admitsource, hospitalid
  sensitive          unchanged    dx_system: organ system with most diagnosis entries in the
                                  first 24 h (used by l-diversity and t-closeness)
  insensitive        unchanged    the remaining binary clinical features (labs, meds,
                                  diagnoses, treatments): model features only
  outcome            unchanged    mortality, prolonged_los
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .hierarchy import MISSING, Hierarchy, flat_hierarchy, mapping_hierarchy

ID = "adm"
QIS = ["age_bin", "gender", "ethnicity", "unittype", "admitsource", "hospitalid"]
QI_BLOCKS = ["age_bin", "gender", "ethnicity", "unittype", "admitsource"]
SENSITIVE = "dx_system"
TASKS = ["mortality", "prolonged_los"]
NO_DX = "no diagnosis recorded"


class Dataset:
    def __init__(self, table: pd.DataFrame, X_clinical: sp.csr_matrix, clinical_names: list[str]):
        self.table = table                  # one row per admission: id, split, labels, QIs, sensitive
        self.X = X_clinical                 # insensitive binary features, rows aligned with table
        self.clinical_names = clinical_names


def load(folder: str | Path) -> Dataset:
    folder = Path(folder)
    co = pd.read_csv(folder / "cohort.csv")
    X = sp.load_npz(folder / "features.npz").tocsr()
    vocab = json.load(open(folder / "vocab.json"))
    if X.shape != (len(co), len(vocab)):
        raise ValueError(f"features {X.shape} do not match cohort ({len(co)}) and vocab ({len(vocab)})")
    block = np.array([v.split("=", 1)[0] for v in vocab])
    value = [v.split("=", 1)[1] if "=" in v else v for v in vocab]

    t = co.drop(columns=[c for c in ("uniquepid",) if c in co]).copy()
    t["hospitalid"] = co["hospitalid"].astype(str)
    Xc = X.tocsc()
    for b in QI_BLOCKS:
        cols = np.where(block == b)[0]
        sub = Xc[:, cols].toarray()
        lab = np.full(len(co), MISSING, dtype=object)
        has = sub.sum(axis=1) > 0
        lab[has] = [value[cols[j]] for j in sub[has].argmax(axis=1)]
        lab = np.where(lab == "missing", MISSING, lab)
        t[b] = lab

    # sensitive attribute: dominant diagnosis system (first segment of the eICU diagnosis path)
    dx_cols = np.where(block == "dx")[0]
    systems = [value[c].split("|")[0] for c in dx_cols]
    Xdx = X[:, dx_cols].tocsr()
    sens = []
    for i in range(len(co)):
        row = Xdx.indices[Xdx.indptr[i]:Xdx.indptr[i + 1]]
        if len(row) == 0:
            sens.append(NO_DX)
        else:
            c = Counter(systems[j] for j in row)
            sens.append(sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0])
    t[SENSITIVE] = sens

    keep = np.where(~np.isin(block, QI_BLOCKS))[0]
    return Dataset(t.reset_index(drop=True), X[:, keep].tocsr(), [vocab[i] for i in keep])


# ----------------------------------------------------------------------------- hierarchies
# age_bin holds training-set quartiles (0 = youngest) from Pfohl/preprocess_eicu.py; the raw
# ages are not in the cleaned extract, so the finest age level available is the quartile.
AGE_L1 = {"0": "0-1", "1": "0-1", "2": "2-3", "3": "2-3"}
ETHNICITY_L1 = {"Caucasian": "Caucasian", "African American": "African American", "Hispanic": "Hispanic",
                "Asian": "Other/Unknown", "Native American": "Other/Unknown", "Other/Unknown": "Other/Unknown"}
ETHNICITY_L2 = {"Caucasian": "Caucasian", "African American": "Non-Caucasian", "Hispanic": "Non-Caucasian",
                "Other/Unknown": "Non-Caucasian"}
UNIT_L1 = {"Med-Surg ICU": "General ICU", "MICU": "General ICU", "SICU": "General ICU",
           "CCU-CTICU": "Cardiac ICU", "CTICU": "Cardiac ICU", "CSICU": "Cardiac ICU", "Cardiac ICU": "Cardiac ICU",
           "Neuro ICU": "Neuro ICU"}
SOURCE_L1 = {"Emergency Department": "Emergency", "Operating Room": "Surgery", "Recovery Room": "Surgery",
             "PACU": "Surgery", "Floor": "Within hospital", "Acute Care/Floor": "Within hospital",
             "Step-Down Unit (SDU)": "Within hospital", "ICU to SDU": "Within hospital",
             "Other ICU": "Within hospital", "Direct Admit": "External", "Other Hospital": "External"}
DX_L1 = {"cardiovascular": "cardiopulmonary", "pulmonary": "cardiopulmonary",
         "neurologic": "neuro/trauma", "burns/trauma": "neuro/trauma", "toxicology": "neuro/trauma",
         "infectious diseases": "infection/other medical", "gastrointestinal": "infection/other medical",
         "renal": "infection/other medical", "endocrine": "infection/other medical",
         "hematology": "infection/other medical", "oncology": "infection/other medical",
         "general": "infection/other medical", "transplant": "infection/other medical",
         "surgery": "infection/other medical", NO_DX: "none"}


def build_hierarchies(t: pd.DataFrame) -> dict[str, Hierarchy]:
    v = {q: sorted(t[q].astype(str).unique()) for q in QIS}
    return {
        "age_bin": mapping_hierarchy("age_bin", v["age_bin"], [AGE_L1]),                       # 3 levels
        "gender": flat_hierarchy("gender", v["gender"]),                                        # 2 levels
        "ethnicity": mapping_hierarchy("ethnicity", v["ethnicity"], [ETHNICITY_L1, ETHNICITY_L2],
                                       default=["Other/Unknown", "Non-Caucasian"]),             # 4 levels
        "unittype": mapping_hierarchy("unittype", v["unittype"], [UNIT_L1], default=["General ICU"]),  # 3
        "admitsource": mapping_hierarchy("admitsource", v["admitsource"], [SOURCE_L1],
                                         default=["External"]),                                 # 3 levels
        "hospitalid": flat_hierarchy("hospitalid", v["hospitalid"]),                            # 2 levels
    }


def sensitive_hierarchy(t: pd.DataFrame) -> Hierarchy:
    return mapping_hierarchy(SENSITIVE, sorted(t[SENSITIVE].unique()), [DX_L1],
                             default=["infection/other medical"])
