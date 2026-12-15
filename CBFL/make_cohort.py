"""Combine the CBFL cohort into one file: task_data/cohort.csv
(same idea as the group's cohort.csv, so the two can be compared side by side).

Columns:
  patientunitstayid           ICU stay ID (eICU)
  patienthealthsystemstayid   hospital admission ID (eICU)
  hospitalid                  real eICU hospital
  client                      CBFL client (1-3)
  icu_mortality               1 = died in the ICU (unitdischargestatus), the label CBFL uses
  hospital_mortality          1 = died before hospital discharge (hospitaldischargestatus), the group's label
  split0 ... split4           1 = test, 0 = train, for each of the 5 splits
Run after prep_demo.py and make_splits.py.
"""
import os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'
D = BASE + 'task_data/'

m = pd.read_csv(D + 'mortality.csv').rename(columns={'hospitalid': 'client', 'expired': 'icu_mortality'})
p = pd.read_csv(BASE + 'eicu/patient.csv.gz', usecols=['patientunitstayid', 'hospitalid', 'hospitaldischargestatus'])
p['hospital_mortality'] = (p['hospitaldischargestatus'] == 'Expired').astype(int)
s = pd.read_csv(D + 'splits.csv')

cohort = (m.merge(p[['patientunitstayid', 'hospitalid', 'hospital_mortality']], on='patientunitstayid')
           .merge(s, on='patientunitstayid'))
cols = ['patientunitstayid', 'patienthealthsystemstayid', 'hospitalid', 'client',
        'icu_mortality', 'hospital_mortality'] + [f'split{i}' for i in range(5)]
cohort[cols].to_csv(D + 'cohort.csv', index=False)

print(f'cohort.csv written: {len(cohort)} patients, {cohort.hospitalid.nunique()} hospitals, 3 clients')
print(f'ICU deaths: {cohort.icu_mortality.sum()} | hospital deaths: {cohort.hospital_mortality.sum()}')
print(cohort.groupby('client')[['icu_mortality', 'hospital_mortality']].agg(['size', 'sum']).to_string())
