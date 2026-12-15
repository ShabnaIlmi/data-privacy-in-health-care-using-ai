#!/usr/bin/env python3
"""
CBFL (Huang et al., 2019) on the shared eICU setup (Run B).

    Huang L, Shea AL, Qian H, Masurkar A, Deng H, Liu D (2019). Patient clustering
    improves efficiency of federated machine learning to predict mortality and
    hospital stay time using distributed electronic medical records.
    Journal of Biomedical Informatics 99:103291.

Data, baselines and evaluation come from pfohl_fl_dp.py in this folder, so CBFL is
compared on the same patients (cohort.csv), features (features.npz, first 24 h),
5 region clients, train/val/test split, label, model type (logistic regression),
FedAvg schedule (1 local epoch per round, 30 rounds), hyperparameter grid,
model selection rule (best round per client, best settings by mean local
validation AUROC) and test metrics (AUROC with DeLong CI, AUPRC).

CBFL method:
  1. Federated denoising autoencoder. Each client trains locally and the server
     averages the weights, weighted by client size.
  2. Each client encodes its training patients and sends one average encoding.
     The server runs k-means on these averages and every patient is assigned to
     the nearest community centre.
  3. One prediction model per community, trained with FedAvg. Each community
     model is averaged across clients, weighted by that client's community size.
     A patient is predicted by its community's model.

Settings from the paper: autoencoder 200-100-50-100-200 ReLU, sigmoid output,
5 local epochs, Adam lr 1e-3. Settings not given in the paper (options below):
masking-noise rate (0.2), autoencoder rounds (5), K values ({2, 3}; with 5 clients
k-means runs on 5 averages, so K must be below 5).

Usage:
  python preprocess_eicu.py --eicu <eICU folder> --out data_demo --client-by region --min-train-admissions 50
  python cbfl_shared.py --task prolonged_los --out results_cbfl
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import KMeans

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default=os.path.dirname(os.path.abspath(__file__)), help="folder containing pfohl_fl_dp.py")
ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_demo"), help="folder with cohort.csv / features.npz")
ap.add_argument("--task", choices=["mortality", "prolonged_los"], default="prolonged_los")
ap.add_argument("--out", default="results_cbfl")
ap.add_argument("--lr", nargs="+", type=float, default=[1e-4, 1e-3, 1e-2])
ap.add_argument("--batch", nargs="+", type=int, default=[64, 256])
ap.add_argument("--k", nargs="+", type=int, default=[2, 3])
ap.add_argument("--rounds", type=int, default=30)
ap.add_argument("--ae-rounds", type=int, default=5)
ap.add_argument("--ae-epochs", type=int, default=5)
ap.add_argument("--ae-noise", type=float, default=0.2)
ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args()

sys.path.insert(0, os.path.abspath(A.ref))
import pfohl_fl_dp as P  # noqa: E402

os.makedirs(A.out, exist_ok=True)
prefix = os.path.join(A.out, f"{A.task}_lr")
hosps, d = P.load_data(A.data, A.task)
P.log(f"{len(hosps)} clients, {d} features, task {A.task}")


# ------------------------------------------------------------------ step 1: autoencoder
class AE(nn.Module):
    """Huang et al.: hidden layers 200-100-50-100-200, ReLU, sigmoid output."""

    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 200), nn.ReLU(), nn.Linear(200, 100), nn.ReLU(),
                                 nn.Linear(100, 50), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(50, 100), nn.ReLU(), nn.Linear(100, 200), nn.ReLU(),
                                 nn.Linear(200, d), nn.Sigmoid())

    def forward(self, x):
        return self.dec(self.enc(x))


def train_autoencoder():
    P.set_seed(A.seed)
    g = AE(d)
    w = np.array([h.Xtrain.shape[0] for h in hosps], float)
    w /= w.sum()
    bce = nn.BCELoss()
    for r in range(A.ae_rounds):
        states = []
        for h in hosps:
            m = AE(d)
            m.load_state_dict(g.state_dict())
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            rng = np.random.default_rng(A.seed + h.id + 100 * r)
            for _ in range(A.ae_epochs):
                for xb, _ in P.batches(h.Xtrain, h.ytrain, 64, True, rng):
                    mask = (torch.rand_like(xb) > A.ae_noise).float()  # denoising: drop inputs
                    opt.zero_grad()
                    bce(m(xb * mask), xb).backward()
                    opt.step()
            states.append(m.state_dict())
        g.load_state_dict({k: sum(float(wi) * s[k] for wi, s in zip(w, states)) for k in states[0]})
        P.log(f"autoencoder round {r + 1}/{A.ae_rounds} done")
    return g


@torch.no_grad()
def encode(ae, X):
    ae.eval()
    return np.concatenate([ae.enc(xb).numpy() for xb, _ in
                           P.batches(X, np.zeros(X.shape[0], np.float32), 4096, False)])


t0 = time.time()
ae = train_autoencoder()
emb = {h.id: {s: encode(ae, getattr(h, "X" + s)) for s in ("train", "val", "test")} for h in hosps}
avg = np.stack([emb[h.id]["train"].mean(0) for h in hosps])   # the ONLY thing each client sends
t_ae = time.time() - t0


# ------------------------------------------------------------------ step 2: communities
def communities(K):
    km = KMeans(n_clusters=K, random_state=A.seed, n_init=10).fit(avg)
    return {h.id: {s: km.predict(emb[h.id][s]) for s in ("train", "val", "test")} for h in hosps}


# ------------------------------------------------------------------ step 3: community FedAvg
def cbfl(K, hp, comm):
    """FedAvg per community, same schedule as fedavg (1 local epoch per round)."""
    P.set_seed(A.seed)
    gms = [P.Net(d, 0) for _ in range(K)]
    curve = []
    best = {h.id: dict(val_auc=None, round=None, test_pred=None, train_pred=None) for h in hosps}
    rngs = {h.id: np.random.default_rng(A.seed + h.id) for h in hosps}

    def predict_all(h, part):
        X, c = getattr(h, "X" + part), comm[h.id][part]
        out = np.zeros(X.shape[0], np.float32)
        for k in range(K):
            idx = np.where(c == k)[0]
            if len(idx):
                out[idx] = P.predict(gms[k], X[idx])
        return out

    for r in range(1, A.rounds + 1):
        for k in range(K):
            g = {n: v.clone() for n, v in gms[k].state_dict().items()}
            states, sizes = [], []
            for h in hosps:
                idx = np.where(comm[h.id]["train"] == k)[0]
                if len(idx) == 0:
                    continue
                m = P.Net(d, 0)
                m.load_state_dict(g)
                opt = torch.optim.Adam(m.parameters(), lr=hp["lr"])
                P.train_epoch(m, opt, h.Xtrain[idx], h.ytrain[idx], hp["batch"], rngs[h.id])
                states.append(m.state_dict())
                sizes.append(len(idx))                      # m_k: community size at this client
            if states:
                w = np.array(sizes, float) / sum(sizes)
                gms[k].load_state_dict({n: sum(float(wi) * s[n] for wi, s in zip(w, states)) for n in g})
        vals = []
        for h in hosps:
            a = P.auroc(h.yval, predict_all(h, "val"))
            vals.append(a)
            b = best[h.id]
            if b["test_pred"] is None or P.better(a, b["val_auc"]):
                b.update(val_auc=a, round=r, test_pred=predict_all(h, "test"),
                         train_pred=predict_all(h, "train"))
        curve.append(float(np.nanmean(vals)))
    return best, curve


def fedavg_curve(hp):
    """FedAvg re-run only to record mean validation AUROC per round."""
    P.set_seed(A.seed)
    clients = [P.Client(h, d, hp, A.seed) for h in hosps]
    gm = P.Net(d, 0)
    w = np.ones(len(hosps)) / len(hosps)   # unweighted, as in run_fedavg
    curve = []
    for _ in range(A.rounds):
        g = {k: v.clone() for k, v in gm.state_dict().items()}
        states = [c.train_round(g) for c in clients]
        gm.load_state_dict({k: sum(float(wi) * s[k] for wi, s in zip(w, states)) for k in g})
        curve.append(float(np.nanmean([P.auroc(h.yval, P.predict(gm, h.Xval)) for h in hosps])))
    return curve


t1 = time.time()
best = None
for K in A.k:
    comm = communities(K)
    sizes = {h.id: np.bincount(comm[h.id]["train"], minlength=K).tolist() for h in hosps}
    for hp in P.grid(A.lr, A.batch, [0]):
        res, curve = cbfl(K, hp, comm)
        mv = P.mean_val(res)
        P.log(f"cbfl K={K} {hp}: mean local val AUROC {mv:.3f}  community sizes {sizes}")
        if best is None or P.better(mv, best[0]):
            best = (mv, dict(hp, K=K), res, curve, sizes, comm)
t_cbfl = time.time() - t1 + t_ae
mv, hp_best, R_cbfl, curve_cbfl, sizes_best, comm_best = best
for r in R_cbfl.values():
    r["hp"] = hp_best

# ------------------------------------------------------------------ baselines (pfohl_fl_dp.py, unchanged)
R, times = {}, {}
for name, fn in [("local", P.run_local), ("central", P.run_central), ("fedavg", P.run_fedavg)]:
    s = time.time()
    R[name] = fn(hosps, d, SimpleArgs := type("A", (), dict(
        lr=A.lr, batch=A.batch, hidden=[0], epochs=30, rounds=A.rounds, weighted=False, seed=A.seed)))
    times[name] = time.time() - s
R["cbfl"] = R_cbfl
times["cbfl"] = t_cbfl
fed_hp = next(iter(R["fedavg"].values()))["hp"]
curve_fed = fedavg_curve(fed_hp)

# ------------------------------------------------------------------ evaluation (pfohl_fl_dp.py functions)
rows = []
for h in hosps:
    row = dict(client=h.id, n_train=h.Xtrain.shape[0], n_test=len(h.ytest), n_test_pos=int(h.ytest.sum()))
    for k in ("local", "central", "fedavg", "cbfl"):
        p = R[k][h.id]["test_pred"]
        a, lo, hi = P.auc_ci(h.ytest, p)
        row.update({f"{k}_auroc": a, f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_auprc": P.auprc(h.ytest, p)})
    for ref in ("local", "fedavg"):
        dd, dlo, dhi, pv = P.diff_ci(h.ytest, R["cbfl"][h.id]["test_pred"], R[ref][h.id]["test_pred"])
        row.update({f"cbfl_minus_{ref}": dd, f"cbfl_vs_{ref}_lo": dlo, f"cbfl_vs_{ref}_hi": dhi,
                    f"cbfl_vs_{ref}_p": pv})
    row.update(cbfl_best_round=R["cbfl"][h.id]["round"], fedavg_best_round=R["fedavg"][h.id]["round"])
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(prefix + "_results.csv", index=False)

# communication: model sizes in float32 MB, up + down, every client every round
MB = 4 / 1e6
lr_params = d + 1
ae_params = sum(p.numel() for p in ae.parameters())
C = len(hosps)
K = hp_best["K"]
comm_mb = dict(
    fedavg=round(C * A.rounds * 2 * lr_params * MB, 2),
    cbfl=round((C * A.ae_rounds * 2 * ae_params + C * A.rounds * 2 * K * lr_params) * MB, 2),
)

summary = {}
for k in ("local", "central", "fedavg", "cbfl"):
    summary[k] = dict(mean_test_auroc=float(np.nanmean(df[f"{k}_auroc"])),
                      mean_test_auprc=float(np.nanmean(df[f"{k}_auprc"])),
                      hyperparameters=next(iter(R[k].values())).get("hp"),
                      train_time_sec=round(times[k], 1))
summary["cbfl"].update(
    community_sizes_train=sizes_best,
    improves_on_fedavg=int((df.cbfl_minus_fedavg > 0).sum()),
    significantly_better_than_fedavg=int((df.cbfl_vs_fedavg_lo > 0).sum()),
    significantly_worse_than_fedavg=int((df.cbfl_vs_fedavg_hi < 0).sum()),
    improves_on_local=int((df.cbfl_minus_local > 0).sum()),
    communication_MB=comm_mb["cbfl"], fedavg_communication_MB=comm_mb["fedavg"],
    shared_by_each_client="autoencoder weights, one average encoding (50 numbers), community model weights",
)
target = 0.95 * max(max(curve_fed), max(curve_cbfl))
first = lambda c: next((i + 1 for i, v in enumerate(c) if v >= target), None)
summary["rounds"] = dict(target_mean_val_auroc=round(target, 4),
                         fedavg_rounds_to_target=first(curve_fed),
                         cbfl_rounds_to_target=first(curve_cbfl),
                         fedavg_curve=[round(v, 4) for v in curve_fed],
                         cbfl_curve=[round(v, 4) for v in curve_cbfl])
with open(prefix + "_summary.json", "w") as fh:
    json.dump(summary, fh, indent=2, default=str)
np.savez_compressed(prefix + "_test_predictions.npz",
                    **{f"{k}_{h.id}": R[k][h.id]["test_pred"] for k in R for h in hosps},
                    **{f"y_{h.id}": h.ytest for h in hosps},
                    **{f"{k}_{h.id}_train": R[k][h.id]["train_pred"] for k in R for h in hosps},
                    **{f"ytrain_{h.id}": h.ytrain for h in hosps})

# membership-inference attack (mia.py, loss threshold), same for every method
import mia  # noqa: E402
for k in ("local", "central", "fedavg", "cbfl"):
    r = mia.attack(np.concatenate([R[k][h.id]["train_pred"] for h in hosps]),
                   np.concatenate([h.ytrain for h in hosps]),
                   np.concatenate([R[k][h.id]["test_pred"] for h in hosps]),
                   np.concatenate([h.ytest for h in hosps]), seed=A.seed)
    summary[k].update(mia_auc=round(r["attack_auc"], 4), mia_advantage=round(r["attack_advantage"], 4))
with open(prefix + "_summary.json", "w") as fh:
    json.dump(summary, fh, indent=2, default=str)
pd.DataFrame(dict(round=range(1, A.rounds + 1), fedavg=curve_fed, cbfl=curve_cbfl)).to_csv(
    prefix + "_val_curve.csv", index=False)

print("\n" + df[["client", "n_test", "n_test_pos", "local_auroc", "central_auroc", "fedavg_auroc",
                 "cbfl_auroc", "cbfl_minus_fedavg", "cbfl_vs_fedavg_p"]].round(3).to_string(index=False))
print(json.dumps({k: v for k, v in summary.items() if k != "rounds"}, indent=1, default=str))
print(json.dumps({k: v for k, v in summary["rounds"].items() if "curve" not in k}, indent=1))
