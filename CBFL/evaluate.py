import os
"""Group evaluation system for the CBFL part (CM4604 Task 5).

All methods are scored on the SAME 144 test patients per split (5 splits),
from saved patient-level predictions.

Dimensions (as agreed by the group):
  Utility      AUROC, AUPRC, Brier score (pooled over all test patients)
  Fairness     AUROC per client and the worst client
  Cost         communication rounds, data sent (MB), training time
  Privacy      what leaves each client (no formal guarantee for these methods)
"""
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
ROOT = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'  # project folder

BASE = ROOT + ''
pred = pd.concat([pd.read_csv(f) for f in glob.glob(BASE + 'predictions/*.csv')], ignore_index=True)
names = {'central': 'Centralised', 'single': 'Single-site', 'avg': 'FedAvg', 'cbfl': 'CBFL'}

# every method must cover the same test patients
ref = pred[pred.method == 'central'].groupby('split').patientunitstayid.apply(set)
for m in names:
    got = pred[pred.method == m].groupby('split').patientunitstayid.apply(set)
    assert all(got[s] == ref[s] for s in ref.index), f'{m} does not cover the same test patients'

rows, per_split, per_client = [], [], []
for m in names:
    for s in sorted(pred.split.unique()):
        d = pred[(pred.method == m) & (pred.split == s)]
        r = dict(method=names[m], split=s,
                 AUROC=roc_auc_score(d.label, d.pred),
                 AUPRC=average_precision_score(d.label, d.pred),
                 Brier=brier_score_loss(d.label, d.pred))
        if m != 'central':
            site_auc = d.groupby('site').apply(lambda g: roc_auc_score(g.label, g.pred))
            r['worst_client_AUROC'] = site_auc.min()
            for site, a in site_auc.items():
                per_client.append(dict(method=names[m], split=s, client=site, AUROC=a))
        per_split.append(r)
ps = pd.DataFrame(per_split)

# ---- cost (from model sizes and the run log) ----
MB = 4 / 1e6                       # float32
PRED = 153_396                     # prediction network parameters
AE = 776_436 + 37_661 + 63         # meds + dx + physio autoencoders
C, R, K = 3, 15, 3                 # clients, rounds, communities
log = open(BASE + 'run_all.log').read()
secs = lambda key: int(log.split(f'{key} done')[-1].split(' in ')[1].split('s')[0]) / 5
cost = {
    'Centralised': (0, 'all raw records once', secs('central')),
    'Single-site': (0, 0, secs('single')),
    'FedAvg': (R, round(C * R * 2 * PRED * MB, 1), secs('avg')),
    'CBFL': (R + 1, round(C * (R * 2 * K * PRED + 2 * AE) * MB, 1), secs('cbfl')),
}
privacy = {
    'Centralised': 'Raw patient records',
    'Single-site': 'Nothing',
    'FedAvg': 'Model weights',
    'CBFL': 'Encoder weights, one average embedding per client, community model weights',
}

summary = ps.groupby('method', sort=False).agg(['mean', 'std']).drop(columns='split')
out = []
for m in names.values():
    g = summary.loc[m]
    f = lambda k: f"{g[(k, 'mean')]:.3f} ± {g[(k, 'std')]:.3f}" if not np.isnan(g[(k, 'mean')]) else '-'
    out.append({'Method': m, 'AUROC': f('AUROC'), 'AUPRC': f('AUPRC'), 'Brier': f('Brier'),
                'Worst-client AUROC': f('worst_client_AUROC') if 'worst_client_AUROC' in g.index.get_level_values(0) else '-',
                'Comm. rounds': cost[m][0], 'Data sent (MB)': cost[m][1],
                'Train time per run (s)': round(cost[m][2]), 'What leaves each client': privacy[m]})
table = pd.DataFrame(out)
pc = pd.DataFrame(per_client).groupby(['method', 'client'], sort=False).AUROC.agg(['mean', 'std']).round(3)

table.to_csv(BASE + 'evaluation_table.csv', index=False)
ps.round(4).to_csv(BASE + 'evaluation_per_split.csv', index=False)
pc.to_csv(BASE + 'evaluation_per_client.csv')
print(table.to_string(index=False))
print('\nPer-client AUROC (mean, sd over 5 splits):\n', pc.to_string())
print('\nTest set per split: 144 patients, 12 deaths (4 per client). Death rate 8.3% = AUPRC of a random guess.')
