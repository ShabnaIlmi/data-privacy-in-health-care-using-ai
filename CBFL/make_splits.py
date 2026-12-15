import os
"""Fixed train/test splits shared by ALL methods (part of the group evaluation system).
5 splits; in each, 30% of every client's patients go to test, stratified by death,
so each client's test set always has deaths in it."""
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'  # project folder
D = ROOT + 'task_data/'
m = pd.read_csv(D + 'mortality.csv')
out = m[['patientunitstayid']].copy()
for s in range(5):
    test_ids = []
    for c, g in m.groupby('hospitalid'):
        _, te = train_test_split(g['patientunitstayid'], test_size=0.3, stratify=g['expired'], random_state=s)
        test_ids += list(te)
    out[f'split{s}'] = out['patientunitstayid'].isin(test_ids).astype(int)
out.to_csv(D + 'splits.csv', index=False)
t = m.merge(out, on='patientunitstayid')
for s in range(5):
    x = t[t[f'split{s}'] == 1]
    print(f'split{s}: test patients {len(x)}, test deaths {x.expired.sum()}, per client', x.groupby('hospitalid').expired.sum().to_dict())
