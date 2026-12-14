#!/usr/bin/env python3
"""
Reproduction of every experiment in

    Pfohl, Dai & Heller (2019). "Federated and Differentially Private Learning
    for Electronic Health Records". ML4H @ NeurIPS 2019. arXiv:1911.05861

No official code was released. This is a rebuild from the paper's text, using
PyTorch + Opacus (the authors credit TensorFlow Privacy). Run preprocess_eicu.py first.

Experiments (names used on the command line):
  local          each hospital trains alone; grid over lr, batch size, hidden size;
                 selected by that hospital's validation AUROC            (Table 1)
  central        all training data pooled; one model selected on pooled
                 validation AUROC; evaluated on each hospital's test set   (Table 1)
  fedavg         every round each hospital trains 1 local epoch from the global
                 weights, weights are averaged over all hospitals; each hospital
                 keeps the round with its best validation AUROC; global
                 hyperparameters chosen by mean local validation AUROC   (Table 1)
  central_dp     pooled training with DP-SGD; grid over noise multiplier (sigma/S)
                 and clipping norm S in {0.1, 1, 10}; 25 epochs; the paper's
                 Figure 1 setting (sigma/S = 1, S = 10) is always logged   (Fig. 1)
  fed_dp_global  FedAvg with DP-SGD as every hospital's local optimiser, one shared
                 (sigma/S, S) chosen by mean local validation AUROC; 10 rounds
  fed_dp_local   FedAvg + DP-SGD with per-hospital S: sigma/S = 1, each hospital
                 picks S in {0.1, 1, 10} by its local AUROC after 10 epochs of
                 non-collaborative DP training; then 10 federated rounds  (Table S1)

All privacy is reported as epsilon at delta = 1e-5 (RDP accountant).
Test AUROC 95% CIs and CIs of AUROC differences use DeLong's method.

Every choice the paper leaves open is a command-line option and listed in README.md.
"""
import argparse
import itertools
import json
import os
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from scipy.stats import norm
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from opacus.accountants import RDPAccountant

DELTA = 1e-5

RDP_ORDERS = sorted(set(
    [1 + x / 10 for x in range(1, 100)]
    + list(range(11, 256))
    + [256, 512, 1024]
))

DP_VALUES = [0.1, 1.0, 10.0]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- utils
def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


def auroc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def auprc(y, p):
    return float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def better(a, best):
    return best is None or (a == a and (best != best or a > best))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- DeLong
def _midrank(x):
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong(y, preds):
    """Fast DeLong (Sun & Xu, 2014). Returns AUROCs and their covariance matrix."""
    y = np.asarray(y).astype(bool)
    m, n = y.sum(), (~y).sum()
    k = len(preds)
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r, p in enumerate(preds):
        p = np.asarray(p, float)
        x_, y_ = p[y], p[~y]
        tx[r], ty[r] = _midrank(x_), _midrank(y_)
        tz[r] = _midrank(np.concatenate([x_, y_]))
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def auc_ci(y, p):
    if len(np.unique(y)) < 2:
        return (float("nan"),) * 3
    a, c = delong(y, [p])
    h = norm.ppf(0.975) * np.sqrt(c[0, 0])
    return float(a[0]), float(max(0, a[0] - h)), float(min(1, a[0] + h))


def diff_ci(y, p_new, p_ref):
    """AUROC(p_new) - AUROC(p_ref) with a DeLong CI for correlated predictions."""
    if len(np.unique(y)) < 2:
        return (float("nan"),) * 4
    a, c = delong(y, [p_new, p_ref])
    d = a[0] - a[1]
    se = np.sqrt(max(c[0, 0] + c[1, 1] - 2 * c[0, 1], 0))
    h = norm.ppf(0.975) * se
    p = 2 * (1 - norm.cdf(abs(d) / se)) if se > 0 else float("nan")
    return float(d), float(d - h), float(d + h), float(p)


# ----------------------------------------------------------------------------- data
def load_data(data_dir, task):
    X = sp.load_npz(os.path.join(data_dir, "features.npz")).tocsr().astype(np.float32)
    co = pd.read_csv(os.path.join(data_dir, "cohort.csv"))
    y = co[task].to_numpy(np.float32)
    hosps = []
    for hid, g in co.groupby("hospitalid", sort=True):
        h = SimpleNamespace(id=int(hid))
        for s in ("train", "val", "test"):
            idx = g.index[g.split == s].to_numpy()
            setattr(h, "X" + s, X[idx])
            setattr(h, "y" + s, y[idx])
        hosps.append(h)
    return hosps, X.shape[1]


def batches(X, y, bs, shuffle, rng=None):
    n = X.shape[0]
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        j = order[i:i + bs]
        yield torch.from_numpy(X[j].toarray()), torch.from_numpy(y[j])


class CSRDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, torch.from_numpy(y)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i].toarray()[0]), self.y[i]


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    """Logistic regression (hidden=0) or a feedforward net with one hidden layer."""

    def __init__(self, d, hidden=0):
        super().__init__()
        self.net = (nn.Linear(d, 1) if hidden == 0 else
                    nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1)))

    def forward(self, x):
        return self.net(x).squeeze(-1)


LOSS = nn.BCEWithLogitsLoss()


@torch.no_grad()
def predict(model, X, bs=4096):
    model.eval()
    out = [torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy()
           for xb, _ in batches(X, np.zeros(X.shape[0], np.float32), bs, False)]
    model.train()
    return np.concatenate(out) if out else np.zeros(0)


def train_epoch(model, opt, X, y, bs, rng):
    for xb, yb in batches(X, y, bs, True, rng):
        opt.zero_grad()
        LOSS(model(xb.to(DEVICE)), yb.to(DEVICE)).backward()
        opt.step()


def train_epoch_dp(model, opt, loader):

    empty_batches = 0

    for xb, yb in loader:

        opt.zero_grad()

        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        predictions = model(xb)

        if yb.numel() == 0:

            loss = predictions.sum()
            empty_batches += 1

        else:

            loss = LOSS(predictions, yb)

        loss.backward()
        opt.step()

    if empty_batches > 0:

        log(f"Empty Poisson batches processed: {empty_batches}")


def make_private(d, hp, X, y, nm, clip, seed):
    from opacus import PrivacyEngine

    # Reproducible model initialisation
    set_seed(seed)

    model = Net(d, hp["hidden"]).to(DEVICE)

    # Independent sampling randomness
    sampling_generator = torch.Generator(device="cpu")
    sampling_generator.seed()

    # Independent DP noise randomness
    noise_generator = torch.Generator(device=DEVICE)
    noise_generator.seed()

    loader = DataLoader(
        CSRDataset(X, y),
        batch_size=hp["batch"],
        shuffle=True,
        generator=sampling_generator
    )

    opt = torch.optim.Adam(
        model.parameters(),
        lr=hp["lr"]
    )

    pe = PrivacyEngine(
        accountant="rdp",
        secure_mode=False
    )

    model, opt, loader = pe.make_private(
        module=model,
        optimizer=opt,
        data_loader=loader,
        noise_multiplier=nm,
        max_grad_norm=clip,
        poisson_sampling=True,
        noise_generator=noise_generator
    )

    return pe, model, opt, loader



def compose_privacy_histories(histories, delta=DELTA):

    accountant = RDPAccountant()

    for history in histories:

        for noise_multiplier, sample_rate, steps in history:

            for _ in range(steps):

                accountant.step(
                    noise_multiplier=noise_multiplier,
                    sample_rate=sample_rate
                )

    return float(
        accountant.get_epsilon(
            delta=delta,
            alphas=RDP_ORDERS
        )
    )

def grid(lrs, bss, hiddens):
    return [dict(lr=a, batch=b, hidden=c) for a, b, c in itertools.product(lrs, bss, hiddens)]


def pooled(hosps, part):
    return (sp.vstack([getattr(h, "X" + part) for h in hosps]).tocsr(),
            np.concatenate([getattr(h, "y" + part) for h in hosps]))


# ----------------------------------------------------------------------------- non-private
def fit(d, hp, Xtr, ytr, Xva, yva, epochs, seed):
    """Train with Adam; keep the epoch with best validation AUROC."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    m = Net(d, hp["hidden"]).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=hp["lr"])
    best_a, best_s = None, None
    for _ in range(epochs):
        train_epoch(m, opt, Xtr, ytr, hp["batch"], rng)
        a = auroc(yva, predict(m, Xva))
        if better(a, best_a) or best_s is None:
            best_a, best_s = a, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_s)
    return best_a, m


def run_local(hosps, d, A):
    res = {}
    for h in hosps:
        best = None
        for hp in grid(A.lr, A.batch, A.hidden):
            a, m = fit(d, hp, h.Xtrain, h.ytrain, h.Xval, h.yval, A.epochs, A.seed)
            if best is None or better(a, best[0]):
                best = (a, hp, predict(m, h.Xtest), predict(m, h.Xtrain))
        res[h.id] = dict(val_auc=best[0], hp=best[1], test_pred=best[2], train_pred=best[3])
        log(f"local  hospital {h.id}: val AUROC {best[0]:.3f} {best[1]}")
    return res


def run_central(hosps, d, A):
    Xtr, ytr = pooled(hosps, "train")
    Xva, yva = pooled(hosps, "val")
    best = None
    for hp in grid(A.lr, A.batch, A.hidden):
        a, m = fit(d, hp, Xtr, ytr, Xva, yva, A.epochs, A.seed)
        log(f"central {hp}: pooled val AUROC {a:.3f}")
        if best is None or better(a, best[0]):
            best = (a, hp, {h.id: predict(m, h.Xtest) for h in hosps},
                    {h.id: auroc(h.yval, predict(m, h.Xval)) for h in hosps},
                    {h.id: predict(m, h.Xtrain) for h in hosps})
    return {h.id: dict(val_auc=best[3][h.id], pooled_val_auc=best[0], hp=best[1],
                       test_pred=best[2][h.id], train_pred=best[4][h.id]) for h in hosps}


# ----------------------------------------------------------------------------- federated
class Client:
    """One hospital. dp=None -> plain Adam; dp=(sigma/S, S) -> DP-SGD (Opacus)."""

    def __init__(self, h, d, hp, seed, dp=None):
        self.h, self.hp, self.dp = h, hp, dp
        self.rng = np.random.default_rng(seed + h.id)
        if dp is None:
            set_seed(seed + h.id)
            self.model = Net(d, hp["hidden"]).to(DEVICE)
        else:
            self.pe, self.model, self.opt, self.loader = make_private(
                d, hp, h.Xtrain, h.ytrain, dp[0], dp[1], seed + h.id)

    def _module(self):
        return self.model._module if self.dp is not None else self.model

    def train_round(self, global_state):
        self._module().load_state_dict(global_state)
        # ASSUMPTION: fresh Adam moments every round (as in TensorFlow Federated).
        if self.dp is None:
            opt = torch.optim.Adam(self.model.parameters(), lr=self.hp["lr"])
            train_epoch(self.model, opt, self.h.Xtrain, self.h.ytrain, self.hp["batch"], self.rng)
        else:
            self.opt.original_optimizer.state.clear()
            train_epoch_dp(self.model, self.opt, self.loader)
        return {k: v.detach().clone() for k, v in self._module().state_dict().items()}

    def epsilon(self):

        if self.dp is None:
            return 0.0

        return float(
            self.pe.accountant.get_epsilon(
                delta=DELTA,
                alphas=RDP_ORDERS
            )
        )
def federated(hosps, clients, d, hidden, rounds, weighted, seed):
    """FedAvg: 1 local epoch per round, all hospitals every round."""
    set_seed(seed)
    gm = Net(d, hidden).to(DEVICE)
    # ASSUMPTION: unweighted mean ("average across all hospitals"); --weighted uses n_train.
    w = np.array([h.Xtrain.shape[0] for h in hosps], float) if weighted else np.ones(len(hosps))
    w = w / w.sum()
    best = {h.id: dict(val_auc=None, round=None, test_pred=None, train_pred=None,
                       eps_at_round=None)
            for h in hosps}
    for r in range(1, rounds + 1):
        g = {k: v.clone() for k, v in gm.state_dict().items()}
        states = [c.train_round(g) for c in clients]
        gm.load_state_dict({k: sum(float(wi) * s[k] for wi, s in zip(w, states)) for k in g})
        for h, c in zip(hosps, clients):
            a = auroc(h.yval, predict(gm, h.Xval))
            b = best[h.id]
            if b["test_pred"] is None or better(a, b["val_auc"]):
                b.update(val_auc=a, round=r, test_pred=predict(gm, h.Xtest),
                         train_pred=predict(gm, h.Xtrain),
                         eps_at_round=c.epsilon())
    for h, c in zip(hosps, clients):
        best[h.id]["eps_total"] = c.epsilon()
    return best


def mean_val(res):
    v = [r["val_auc"] for r in res.values() if r["val_auc"] == r["val_auc"]]
    return float(np.mean(v)) if v else float("nan")


def run_fedavg(hosps, d, A):
    best = None
    for hp in grid(A.lr, A.batch, A.hidden):
        clients = [Client(h, d, hp, A.seed) for h in hosps]
        res = federated(hosps, clients, d, hp["hidden"], A.rounds, A.weighted, A.seed)
        mv = mean_val(res)
        log(f"fedavg {hp}: mean local val AUROC {mv:.3f}")
        if best is None or better(mv, best[0]):
            best = (mv, hp, res)
    for r in best[2].values():
        r["hp"] = best[1]
    return best[2]


# ----------------------------------------------------------------------------- DP
def run_central_dp(hosps, d, A, out_prefix):
    Xtr, ytr = pooled(hosps, "train")
    Xva, yva = pooled(hosps, "val")
    curves, best = [], None
    central_histories = []
    configs = [(nm, S, hp) for nm in A.dp_noise for S in A.dp_clip
               for hp in grid(A.lr, A.batch, A.hidden)]
    fig1 = (1.0, 10.0)   # the setting shown in the paper's Figure 1
    if not any((nm, S) == fig1 for nm, S, _ in configs):
        configs += [(1.0, 10.0, hp) for hp in grid(A.lr[:1], A.batch[:1], A.hidden[:1])]
    for nm, S, hp in configs:
        pe, m, opt, loader = make_private(d, hp, Xtr, ytr, nm, S, A.seed)
        cb = None
        for e in range(1, A.dp_epochs + 1):
            train_epoch_dp(m, opt, loader)
            a = auroc(yva, predict(m, Xva))

            eps = float(
                pe.accountant.get_epsilon(
                    delta=DELTA,
                    alphas=RDP_ORDERS
                )
            )
            curves.append(dict(noise_multiplier=nm, clip_norm=S, **hp, epoch=e,
                               val_auroc=a, epsilon=eps))
            if cb is None or better(a, cb[0]):
                cb = (a, e, eps, {h.id: predict(m, h.Xtest) for h in hosps},
                      {h.id: auroc(h.yval, predict(m, h.Xval)) for h in hosps},
                      {h.id: predict(m, h.Xtrain) for h in hosps})
        log(f"central_dp sigma/S={nm} S={S} {hp}: best val AUROC {cb[0]:.3f} "
            f"(epoch {cb[1]}, eps {cb[2]:.2f})")
        if best is None or better(cb[0], best[0][0]):
            best = (
                cb,
                dict(noise_multiplier=nm, clip=S, **hp)
            )

        central_histories.append(
            list(pe.accountant.history)
        )

    cdf = pd.DataFrame(curves)
    cdf.to_csv(out_prefix + "_central_dp_curves.csv", index=False)
    plot_fig1(cdf, out_prefix + "_fig1.png")
    cb, cfg = best
    composed_epsilon = compose_privacy_histories(
    central_histories
    )

    log(
        f"Central DP selected epoch epsilon={cb[2]:.4f}, "
        f"Composed training epsilon={composed_epsilon:.4f}"
    )
    assert len(central_histories) == len(configs)

    log(
        f"Accounted configurations: "
        f"{len(central_histories)}/{len(configs)}"
    )
    return {
    h.id: dict(
        val_auc=cb[4][h.id],
        pooled_val_auc=cb[0],
        epoch=cb[1],
        epsilon=composed_epsilon,
        eps_selected=cb[2],
        hp=cfg,
        test_pred=cb[3][h.id],
        train_pred=cb[5][h.id]
    )
    for h in hosps}


def plot_fig1(cdf, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    sub = cdf[(cdf["noise_multiplier"] == 1.0) & (cdf["clip_norm"] == 10.0)]
    if sub.empty:
        return
    keys = ["lr", "batch", "hidden"]
    first = sub.groupby(keys).val_auroc.max().idxmax()
    sub = sub[(sub[keys] == pd.Series(first, index=keys)).all(1)]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(sub.epoch, sub.val_auroc, marker="o")
    ax[0].set(xlabel="epoch", ylabel="validation AUROC", title="Central DP-SGD (σ/S=1, S=10)")
    ax[1].plot(sub.epoch, sub.epsilon, marker="o", color="tab:red")
    ax[1].set(xlabel="epoch", ylabel="ε (δ=1e-5)", title="Privacy cost")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_fed_dp_global(hosps, d, A):

    best = None

    all_histories = {
        h.id: [] for h in hosps
    }

    for nm in A.dp_noise:

        for S in A.dp_clip:

            for hp in grid(A.lr, A.batch, A.hidden):

                clients = [
                    Client(
                        h, d, hp, A.seed,
                        dp=(nm, S)
                    )
                    for h in hosps
                ]

                res = federated(
                    hosps,
                    clients,
                    d,
                    hp["hidden"],
                    A.dp_rounds,
                    A.weighted,
                    A.seed
                )

                # Record all configuration trials
                for h, client in zip(hosps, clients):

                    all_histories[h.id].append(
                        list(client.pe.accountant.history)
                    )

                mv = mean_val(res)

                log(
                    f"fed_dp_global sigma/S={nm} "
                    f"S={S} {hp}: "
                    f"mean local val AUROC {mv:.3f}"
                )

                if best is None or better(mv, best[0]):

                    best = (
                        mv,
                        dict(
                            noise_multiplier=nm,
                            clip=S,
                            **hp
                        ),
                        res
                    )

    for hid, r in best[2].items():

        r["hp"] = best[1]

        r["eps_selected"] = r["eps_total"]

        r["eps_total"] = compose_privacy_histories(
            all_histories[hid]
        )

        log(
            f"Client {hid}: "
            f"Selected epsilon={r['eps_selected']:.4f}, "
            f"Composed training epsilon={r['eps_total']:.4f}"
        )

    return best[2]

def run_fed_dp_local(hosps, d, A):

    hp = dict(
        lr=A.lr[0],
        batch=A.batch[0],
        hidden=A.hidden[0]
    )

    chosen = {}

    # Store preliminary training privacy histories
    selection_histories = {
        h.id: [] for h in hosps
    }

    for h in hosps:

        best = None

        for S in A.dp_clip_local:

            pe, m, opt, loader = make_private(
                d, hp,
                h.Xtrain, h.ytrain,
                1.0, S,
                A.seed + h.id
            )

            for _ in range(A.dp_local_epochs):
                train_epoch_dp(m, opt, loader)

            # NEW: Record privacy cost of every candidate
            selection_histories[h.id].append(
                list(pe.accountant.history)
            )

            a = auroc(
                h.yval,
                predict(m, h.Xval)
            )

            if best is None or better(a, best[0]):
                best = (a, S)

        chosen[h.id] = best[1]

        log(
            f"fed_dp_local hospital {h.id}: "
            f"chose S={best[1]} "
            f"(local val AUROC {best[0]:.3f})"
        )

    # Final federated training
    clients = [
        Client(
            h, d, hp, A.seed,
            dp=(1.0, chosen[h.id])
        )
        for h in hosps
    ]

    res = federated(
        hosps, clients, d,
        hp["hidden"],
        A.dp_rounds,
        A.weighted,
        A.seed
    )

    # NEW: Compose preliminary and final training costs
    for h, client in zip(hosps, clients):

        hid = h.id
        r = res[hid]

        final_history = list(
            client.pe.accountant.history
        )

        selection_epsilon = compose_privacy_histories(
            selection_histories[hid]
        )

        total_epsilon = compose_privacy_histories(
            selection_histories[hid] + [final_history]
        )

        r["eps_selection"] = selection_epsilon

        r["eps_training"] = r["eps_total"]

        r["eps_total"] = total_epsilon

        r["hp"] = dict(
            noise_multiplier=1.0,
            clip=chosen[hid],
            **hp
        )

        log(
            f"Hospital {hid}: "
            f"Selection epsilon={selection_epsilon:.4f}, "
            f"Training epsilon={r['eps_training']:.4f}, "
            f"Composed epsilon={total_epsilon:.4f}"
        )

    return res

# ----------------------------------------------------------------------------- reporting
def table1(hosps, R):
    rows = []
    for h in hosps:
        row = dict(hospital=h.id, n_train=h.Xtrain.shape[0], n_test=len(h.ytest),
                   n_test_pos=int(h.ytest.sum()))
        if "local" in R:
            a, lo, hi = auc_ci(h.ytest, R["local"][h.id]["test_pred"])
            row.update(local_auroc=a, local_lo=lo, local_hi=hi,
                       local_auprc=auprc(h.ytest, R["local"][h.id]["test_pred"]))
        for k in ("central", "fedavg", "central_dp", "fed_dp_global", "fed_dp_local"):
            if k not in R:
                continue
            a, lo, hi = auc_ci(h.ytest, R[k][h.id]["test_pred"])
            row.update({f"{k}_auroc": a, f"{k}_lo": lo, f"{k}_hi": hi,
                        f"{k}_auprc": auprc(h.ytest, R[k][h.id]["test_pred"])})
            if "local" in R:
                dd, dlo, dhi, p = diff_ci(h.ytest, R[k][h.id]["test_pred"],
                                          R["local"][h.id]["test_pred"])
                row.update({f"{k}_minus_local": dd, f"{k}_diff_lo": dlo,
                            f"{k}_diff_hi": dhi, f"{k}_diff_p": p,
                            f"{k}_significant": bool(dlo > 0 or dhi < 0)})
            if "eps_total" in R[k][h.id]:
                row.update({f"{k}_best_round": R[k][h.id]["round"],
                            f"{k}_val_auroc": R[k][h.id]["val_auc"],
                            f"{k}_eps_at_round": R[k][h.id]["eps_at_round"],
                            f"{k}_eps_total": R[k][h.id]["eps_total"]})
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df, R, times=None):
    s = {"n_hospitals": len(df)}
    for k in R:
        s[k] = dict(mean_test_auroc=float(np.nanmean(df[f"{k}_auroc"])) if f"{k}_auroc" in df
                    else float(np.nanmean(df["local_auroc"])),
                    mean_test_auprc=float(np.nanmean(df[f"{k}_auprc"])),
                    hyperparameters=next(iter(R[k].values())).get("hp"))
        if times and k in times:
            s[k]["train_time_sec"] = round(times[k], 1)
        if f"{k}_minus_local" in df:
            s[k].update(improves_on_local=int((df[f"{k}_minus_local"] > 0).sum()),
                        significantly_better=int((df[f"{k}_diff_lo"] > 0).sum()),
                        significantly_worse=int((df[f"{k}_diff_hi"] < 0).sum()))
        if f"{k}_eps_total" in df:
            s[k].update(eps_min=float(df[f"{k}_eps_total"].min()),
                        eps_median=float(df[f"{k}_eps_total"].median()),
                        eps_max=float(df[f"{k}_eps_total"].max()))
        if k == "central_dp":
            r0 = next(iter(R[k].values()))
            s[k].update(epsilon=r0["epsilon"], epoch=r0["epoch"],
                        pooled_val_auroc=r0["pooled_val_auc"])
    if "central" in R:
        s["central"]["pooled_val_auroc"] = next(iter(R["central"].values()))["pooled_val_auc"]
    return s


# ----------------------------------------------------------------------------- main
ALL = ["local", "central", "fedavg", "central_dp", "fed_dp_global", "fed_dp_local"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="output folder of preprocess_eicu.py")
    ap.add_argument("--out", default="results")
    ap.add_argument("--task", choices=["mortality", "prolonged_los"], required=True)
    ap.add_argument("--model", choices=["lr", "mlp"], required=True,
                    help="lr = logistic regression, mlp = one hidden layer")
    ap.add_argument("--experiments", nargs="+", choices=ALL, default=ALL)
    # Grids: the paper names the searched dimensions but not their values.
    ap.add_argument("--lr", nargs="+", type=float, default=[1e-4, 1e-3, 1e-2])
    ap.add_argument("--batch", nargs="+", type=int, default=[64, 256])
    ap.add_argument("--hidden", nargs="+", type=int, default=[64, 256],
                    help="hidden sizes for --model mlp (ignored for lr)")
    ap.add_argument("--epochs", type=int, default=30, help="max epochs, non-DP (not stated)")
    ap.add_argument("--rounds", type=int, default=30, help="FedAvg rounds, non-DP (not stated)")
    # DP settings stated in the paper.
    ap.add_argument("--dp-noise", nargs="+", type=float, default=DP_VALUES, help="sigma/S grid")
    ap.add_argument("--dp-clip", nargs="+", type=float, default=DP_VALUES, help="S grid")
    ap.add_argument("--dp-clip-local", nargs="+", type=float, default=DP_VALUES)
    ap.add_argument("--dp-epochs", type=int, default=25, help="central DP epochs (paper: 25)")
    ap.add_argument("--dp-rounds", type=int, default=10, help="federated DP rounds (paper: 10)")
    ap.add_argument("--dp-local-epochs", type=int, default=10,
                    help="local DP epochs used to pick S per hospital (paper: 10)")
    ap.add_argument("--weighted", action="store_true", help="weight FedAvg by n_train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="tiny grids for a smoke test")
    A = ap.parse_args()

    if A.model == "lr":
        A.hidden = [0]
    if A.quick:
        A.lr, A.batch, A.hidden = [1e-3], [256], A.hidden[:1]
        A.epochs = A.rounds = 3
        A.dp_noise, A.dp_clip, A.dp_epochs, A.dp_rounds, A.dp_local_epochs = [1.0], [10.0], 3, 3, 2

    os.makedirs(A.out, exist_ok=True)
    prefix = os.path.join(A.out, f"{A.task}_{A.model}")
    hosps, d = load_data(A.data, A.task)
    log(f"{len(hosps)} hospitals, {d} features, device {DEVICE}, task {A.task}, model {A.model}")

    R, times = {}, {}
    runners = dict(local=run_local, central=run_central, fedavg=run_fedavg,
                   fed_dp_global=run_fed_dp_global, fed_dp_local=run_fed_dp_local)
    for e in A.experiments:
        log(f"=== {e} ===")
        t0 = time.time()
        R[e] = run_central_dp(hosps, d, A, prefix) if e == "central_dp" else runners[e](hosps, d, A)
        times[e] = time.time() - t0   # includes the hyperparameter grid search

    df = table1(hosps, R)
    df.to_csv(prefix + "_results.csv", index=False)
    np.savez_compressed(prefix + "_test_predictions.npz",
                        **{f"{e}_{hid}": R[e][hid]["test_pred"] for e in R for hid in R[e]},
                        **{f"y_{h.id}": h.ytest for h in hosps},
                        **{f"{e}_{hid}_train": R[e][hid]["train_pred"] for e in R for hid in R[e]},
                        **{f"ytrain_{h.id}": h.ytrain for h in hosps})
    s = summarise(df, R, times)
    with open(prefix + "_summary.json", "w") as fh:
        json.dump(s, fh, indent=2, default=str)
    log("summary:\n" + json.dumps(s, indent=2, default=str))


if __name__ == "__main__":
    main()