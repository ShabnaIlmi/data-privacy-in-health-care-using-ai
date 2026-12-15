"""Collect ALL sensitivity settings into one table (nothing filtered out)."""
import glob
import json
import os
import re

import pandas as pd

rows = []
for d in sorted(glob.glob('sens/K*_ae*_noise*/')):
    name = os.path.basename(d.rstrip('/'))
    K, R, N = re.match(r'K(\d+)_ae(\d+)_noise([\d.]+)', name).groups()
    s = json.load(open(d + 'prolonged_los_lr_summary.json'))
    res = pd.read_csv(d + 'prolonged_los_lr_results.csv')
    vals = [float(v) for v in re.findall(r'cbfl K=\d+ .*?mean local val AUROC ([\d.]+)', open(d.rstrip('/') + '.log').read())]
    rows.append(dict(K=int(K), ae_rounds=int(R), ae_noise=float(N),
                     val_auroc=max(vals),
                     test_auroc=s['cbfl']['mean_test_auroc'],
                     test_auprc=s['cbfl']['mean_test_auprc'],
                     fedavg_test_auroc=s['fedavg']['mean_test_auroc'],
                     clients_better_than_fedavg=int((res.cbfl_minus_fedavg > 0).sum()),
                     significantly_better=s['cbfl']['significantly_better_than_fedavg'],
                     significantly_worse=s['cbfl']['significantly_worse_than_fedavg'],
                     lr=s['cbfl']['hyperparameters']['lr'], batch=s['cbfl']['hyperparameters']['batch']))
df = pd.DataFrame(rows).sort_values(['K', 'ae_rounds', 'ae_noise'])
df['beats_fedavg'] = df.test_auroc > df.fedavg_test_auroc
df.round(4).to_csv('sensitivity_all_settings.csv', index=False)

head = df.loc[df.val_auroc.idxmax()]
print(df.round(3).to_string(index=False))
print(f"\nSettings tried: {len(df)} | CBFL beat FedAvg (0.703) on test in {int(df.beats_fedavg.sum())} of {len(df)}")
print(f"Test AUROC range: {df.test_auroc.min():.3f} to {df.test_auroc.max():.3f}, median {df.test_auroc.median():.3f}")
print(f"Headline (best VALIDATION): K={head.K}, ae_rounds={head.ae_rounds}, noise={head.ae_noise} "
      f"-> val {head.val_auroc:.3f}, test {head.test_auroc:.3f}")
print('Mean test AUROC by K:', df.groupby('K').test_auroc.mean().round(3).to_dict())
print('Any setting significantly better than FedAvg in any client:', int(df.significantly_better.sum()))
