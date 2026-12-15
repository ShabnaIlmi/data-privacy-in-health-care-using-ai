"""Data prep for CBFL on the open eICU demo.

Same cleaning as G2Lab/pcfbl fl_task_data_processing.ipynb (Elhussein & Gursoy 2023):
  - drugs and vital signs from the first 48 hours of the ICU stay
  - patients with >= 4 drugs, >= 3 ICD-9 diagnoses, all 7 physio exams, and demographics
  - first ICU stay per hospital admission
  - label = ICU mortality (unitdischargestatus == 'Expired')

Changed for the demo (only ~10-40 patients per hospital, 186 hospitals):
  - hospitals are grouped into N_CLIENTS virtual clients instead of
    keeping hospitals with >= 250 patients (none in the demo qualify)
  - all eligible patients are kept (no sampling to 250 per site)
"""
import os
import re
import sys
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'  # project folder

pd.options.mode.chained_assignment = None

RAW = sys.argv[1] if len(sys.argv) > 1 else ROOT + 'eicu/'
BASE = sys.argv[2] if len(sys.argv) > 2 else ROOT + ''
N_CLIENTS = 3
SEED = 1
SAVE = BASE + 'task_data/'
os.makedirs(SAVE, exist_ok=True)

patient = pd.read_csv(f'{RAW}patient.csv.gz')
drugs = pd.read_csv(f'{RAW}medication.csv.gz')
diagnosis = pd.read_csv(f'{RAW}diagnosis.csv.gz')
obs = pd.read_csv(f'{RAW}physicalExam.csv.gz')

# ---------- physio (same as original) ----------
num = r'^-?\d+$'
gcs = obs[obs['physicalexampath'].str.contains('GCS', na=False)]
gcs = gcs[gcs['physicalexamtext'].apply(lambda x: bool(re.match(num, str(x))))]
gcs['physicalexamvalue'] = [
    f'GCS_{m.group(1)}' if (m := re.search(r'GCS/(\w+)\sScore/(\d+)', p)) else 'GCS_total'
    for p in gcs['physicalexampath']]
gcs = gcs[gcs['physicalexamvalue'] != 'GCS_total']
vs = obs[obs['physicalexampath'].str.contains('Vital Sign', na=False)]
vs = vs[vs['physicalexamvalue'].isin(['HR Current', 'BP (systolic) Current', 'Resp Current', 'O2 Sat% Current'])]
vs = vs[vs['physicalexamtext'].apply(lambda x: bool(re.match(num, str(x))))]
physio = pd.concat([gcs, vs])
physio['physicalexamtext'] = physio['physicalexamtext'].astype(int)
physio = physio[['patientunitstayid', 'physicalexamoffset', 'physicalexamvalue', 'physicalexamtext']]
physio.columns = ['patientunitstayid', 'physicalexamoffset', 'exam', 'value']
physio = physio[physio['physicalexamoffset'] <= 48 * 60]
cov = physio.groupby('patientunitstayid')['exam'].nunique()
PIDS_PHYS = set(cov[cov == 7].index)

# ---------- drugs (same as original) ----------
drugs = drugs[(drugs['drugordercancelled'] == 'No') & (drugs['drugstartoffset'] <= 48 * 60)]
drugs = drugs[['patientunitstayid', 'drugname']].dropna()
PIDS_MED = set(drugs.groupby('patientunitstayid').size().loc[lambda s: s >= 4].index)

# ---------- diagnoses (same as original) ----------
def icd4(s):
    if not s.startswith('E'):
        return s[:5] if len(s) > 5 else s
    return s[:6] if len(s) > 6 else s

dx = diagnosis[['patientunitstayid']].copy()
dx['icd9code'] = diagnosis['icd9code'].str.split(',').str.get(0)
dx = dx.dropna()
dx['icd9code'] = dx['icd9code'].apply(icd4)
dx = dx[~dx['icd9code'].str.contains(r'^\D+')]
PIDS_DX = set(dx.groupby('patientunitstayid').size().loc[lambda s: s >= 3].index)

# ---------- demographics ----------
demo = patient[['patientunitstayid', 'age', 'admissionheight', 'admissionweight']].copy()
demo['age'] = demo['age'].replace('> 89', '90')
demo = demo.dropna()
PIDS_DEMO = set(demo['patientunitstayid'])

PIDS = PIDS_PHYS & PIDS_MED & PIDS_DX & PIDS_DEMO
print('patients with all features:', len(PIDS))

# ---------- outcome, first stay per admission ----------
p = patient[patient['patientunitstayid'].isin(PIDS)].copy()
p = p[p['unitdischargestatus'].isin(['Alive', 'Expired'])]
p['expired'] = (p['unitdischargestatus'] == 'Expired').astype(int)
p = p.sort_values('unitdischargeoffset').groupby('patienthealthsystemstayid').head(1)

# ---------- group hospitals into virtual clients ----------
# hospitals shuffled, then dealt out so each client gets a similar number of deaths
rng = np.random.default_rng(SEED)
h = p.groupby('hospitalid').agg(n=('expired', 'size'), d=('expired', 'sum')).reset_index()
h = h.sample(frac=1, random_state=SEED).sort_values('d', ascending=False, kind='stable')
load = np.zeros(N_CLIENTS)
deaths = np.zeros(N_CLIENTS)
assign = {}
# pass 1: hospitals with deaths -> client with fewest deaths (ties: fewest patients)
# pass 2: hospitals without deaths -> client with fewest patients
for _, r in h.iterrows():
    c = int(np.lexsort((load, deaths))[0]) if r['d'] > 0 else int(np.argmin(load))
    assign[r['hospitalid']] = c + 1
    load[c] += r['n']
    deaths[c] += r['d']
p['real_hospitalid'] = p['hospitalid']
p['hospitalid'] = p['hospitalid'].map(assign)
pd.DataFrame({'real_hospitalid': list(assign), 'client': list(assign.values())}).to_csv(
    SAVE + 'hospital_to_client.csv', index=False)

keep = set(p['patientunitstayid'])
mortality = p[['patientunitstayid', 'patienthealthsystemstayid', 'hospitalid', 'expired']]
demo = demo[demo['patientunitstayid'].isin(keep)].merge(mortality[['patientunitstayid', 'hospitalid']])
dx = dx[dx['patientunitstayid'].isin(keep)]
drugs = drugs[drugs['patientunitstayid'].isin(keep)]
physio = physio[physio['patientunitstayid'].isin(keep)]

# ---------- pivot to patient x feature tables (codes mapped to 1..n) ----------
def to_ids(s):
    m = {v: i for i, v in enumerate(sorted(s.unique()), start=1)}
    return s.map(m), m

drugs['drugid'], drug_map = to_ids(drugs['drugname'])
dx['icd9codeid'], dx_map = to_ids(dx['icd9code'])
physio['examid'], ex_map = to_ids(physio['exam'])
drugs_p = pd.crosstab(drugs['patientunitstayid'], drugs['drugid'])
dx_p = pd.crosstab(dx['patientunitstayid'], dx['icd9codeid'])
physio_p = physio.pivot_table(index='patientunitstayid', columns='examid', values='value')
for t in (drugs_p, dx_p, physio_p):
    t.columns = [str(c) for c in t.columns]
    t.index.name = 'patientunitstayid'

# ---------- save per client (same file layout as original) ----------
counts = []
for c in sorted(mortality['hospitalid'].unique()):
    os.makedirs(f'{SAVE}{c}', exist_ok=True)
    for task in ['cbfl_task', 'avg_task']:
        os.makedirs(f'{BASE}{task}/{c}', exist_ok=True)
    ids = mortality.loc[mortality['hospitalid'] == c, 'patientunitstayid']
    mortality[mortality['hospitalid'] == c].to_csv(f'{SAVE}{c}/mortality.csv', index=False)
    demo[demo['hospitalid'] == c].to_csv(f'{SAVE}{c}/demographics.csv', index=False)
    drugs_p.loc[ids].to_csv(f'{SAVE}{c}/medications.csv')
    dx_p.loc[ids].to_csv(f'{SAVE}{c}/diagnosis.csv')
    physio_p.loc[ids].to_csv(f'{SAVE}{c}/physio.csv')
    counts.append((c, len(ids)))
pd.DataFrame(counts, columns=['hospitalid', 'count']).to_csv(SAVE + 'hospitals.csv', index=False)
# also keep pooled tables for the centralised baseline
mortality.to_csv(SAVE + 'mortality_all.csv', index=False)

summary = mortality.groupby('hospitalid').agg(patients=('expired', 'size'), deaths=('expired', 'sum'),
                                              hospitals=('patientunitstayid', lambda s: p.loc[s.index, 'real_hospitalid'].nunique()))
print(summary.to_string())
print('features: drugs', drugs_p.shape[1], '| diagnoses', dx_p.shape[1], '| physio', physio_p.shape[1])

# ---------- pooled files for the centralised baseline and the shared splits ----------
for f in ['mortality', 'medications', 'diagnosis', 'physio', 'demographics']:
    pd.concat([pd.read_csv(f'{SAVE}{c}/{f}.csv') for c in sorted(mortality['hospitalid'].unique())]).to_csv(
        f'{SAVE}{f}.csv', index=False)
os.makedirs(BASE + 'central_task', exist_ok=True)
for c in sorted(mortality['hospitalid'].unique()):
    os.makedirs(f'{BASE}single_task/{c}', exist_ok=True)
print('pooled files written')
