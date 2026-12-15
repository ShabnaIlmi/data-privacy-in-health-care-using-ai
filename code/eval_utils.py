"""Shared evaluation helpers (added). Every method uses the same test patients and saves
patient-level predictions, so AUROC, AUPRC, Brier and per-client results are comparable."""
import os
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace('\\', '/') + '/'  # project folder (parent of code/)

BASE = ROOT + ''
_last = {'ids': None}

def split_indices(outcome):
    s = int(os.environ.get('SPLIT', '0'))
    sp = pd.read_csv(BASE + 'task_data/splits.csv', index_col='patientunitstayid')[f'split{s}']
    is_test = sp.reindex(outcome.index).fillna(0).values == 1
    _last['ids'] = outcome.index.values[is_test]
    return np.where(~is_test)[0], np.where(is_test)[0]

def save_preds(method, site, cluster, labels, preds):
    s = int(os.environ.get('SPLIT', '0'))
    os.makedirs(BASE + 'predictions', exist_ok=True)
    pd.DataFrame({'method': method, 'split': s, 'site': site, 'cluster': cluster,
                  'patientunitstayid': _last['ids'], 'label': np.ravel(labels),
                  'pred': np.ravel(preds)}).to_csv(
        f'{BASE}predictions/{method}_s{s}_site{site}_c{cluster}.csv', index=False)
