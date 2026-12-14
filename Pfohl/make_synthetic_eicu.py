#!/usr/bin/env python3
"""Write tiny fake eICU tables (same file names and columns) for a smoke test.
The numbers are random; use it only to check that the pipeline runs."""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="synthetic_eicu")
ap.add_argument("--hospitals", type=int, default=4)
ap.add_argument("--per-hospital", type=int, default=400)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)

labs = [f"lab{i}" for i in range(30)]
drugs = [f"drug{i}" for i in range(40)]
dxs = [f"dx|group{i}" for i in range(40)]
txs = [f"tx|proc{i}" for i in range(20)]
P, L, M, D, T = [], [], [], [], []
stay = 0
for h in range(1, a.hospitals + 1):
    for k in range(a.per_hospital):
        adm = h * 100000 + k
        pid = f"{h}-{k // 2}"           # some patients have two admissions
        risk = rng.normal()
        n_units = rng.integers(1, 3)
        los = int(rng.integers(20, 20 * 24) * 60)
        admit_off = -int(rng.integers(0, 600))
        for u in range(n_units):
            stay += 1
            P.append(dict(patientunitstayid=stay, patienthealthsystemstayid=adm, uniquepid=pid,
                          hospitalid=h, gender=rng.choice(["Male", "Female"]),
                          age=str(rng.choice([*range(18, 90), "> 89"])),
                          ethnicity=rng.choice(["Caucasian", "African American", "Asian", None]),
                          unittype=rng.choice(["Med-Surg ICU", "MICU", "CCU-CTICU"]),
                          hospitaladmitsource=rng.choice(["Emergency Department", "Floor", None]),
                          hospitaladmitoffset=admit_off - u * 300,
                          hospitaldischargeoffset=admit_off + los - u * 300,
                          hospitaldischargestatus="Expired" if risk + rng.normal() > 2.2 else "Alive",
                          unitvisitnumber=u + 1))
            for _ in range(rng.integers(5, 25)):
                lab = labs[rng.integers(len(labs))]
                L.append(dict(patientunitstayid=stay, labresultoffset=int(rng.integers(-60, 3000)),
                              labname=lab, labresult=float(rng.normal(risk * (lab < "lab15"), 1))))
            for _ in range(rng.integers(2, 10)):
                M.append(dict(patientunitstayid=stay, drugorderoffset=int(rng.integers(0, 3000)),
                              drugname=drugs[(rng.integers(len(drugs)) + int(risk > 1) * 3) % len(drugs)],
                              drugordercancelled=rng.choice(["No", "Yes"], p=[.95, .05])))
            for _ in range(rng.integers(1, 5)):
                D.append(dict(patientunitstayid=stay, diagnosisoffset=int(rng.integers(0, 3000)),
                              diagnosisstring=dxs[rng.integers(len(dxs))]))
            for _ in range(rng.integers(0, 5)):
                T.append(dict(patientunitstayid=stay, treatmentoffset=int(rng.integers(0, 3000)),
                              treatmentstring=txs[rng.integers(len(txs))]))
H = [dict(hospitalid=h, region=["Midwest", "South", "West", None][(h - 1) % 4])
     for h in range(1, a.hospitals + 1)]
for name, rows in [("hospital", H), ("patient", P), ("lab", L), ("medication", M), ("diagnosis", D), ("treatment", T)]:
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"{name}.csv.gz"), index=False)
print(f"wrote {len(P)} unit stays to {a.out}/")