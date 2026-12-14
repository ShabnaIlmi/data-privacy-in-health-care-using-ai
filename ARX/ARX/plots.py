"""Figures for the ARX reproduction (read the CSVs written by run_arx_eicu.py)."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GREY, TEXT = "#257de0", "#f47230", "#9c9c9c", "#191919"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "font.size": 9, "lines.linewidth": 2, "lines.markersize": 6})


def _k(name: str):
    m = re.fullmatch(r"(\d+)-anonymity(, 5% supp\.)?", name)
    return (int(m.group(1)), bool(m.group(2))) if m else None


def make_figures(out: Path) -> None:
    out = Path(out)
    s = pd.read_csv(out / "arx_configurations.csv")
    u = pd.read_csv(out / "arx_utility.csv")
    s["k"] = s.config.map(lambda c: (_k(c) or (None, None))[0])
    s["supp"] = s.config.map(lambda c: (_k(c) or (None, None))[1])
    ks = s.dropna(subset=["k"])

    fig, ax = plt.subplots(1, 3, figsize=(12, 4.0))
    # A: utility vs k (5% suppression, QIs + clinical features and QIs only)
    for task, col in (("mortality", BLUE), ("prolonged_los", ORANGE)):
        for feat, ls in (("QIs + clinical", "-"), ("QIs only", ":")):
            d = u[(u.task == task) & (u.features == feat)]
            d = d.assign(k=d.method.map(lambda c: (_k(c) or (None, None))[0]),
                         supp=d.method.map(lambda c: (_k(c) or (None, None))[1]))
            d = d[d.supp == True].sort_values("k")  # noqa: E712
            ax[0].plot(d.k, d.test_auroc, ls, color=col, marker="o",
                       label=f"{task.replace('_', ' ')}, {feat}")
            o = u[(u.method == "original") & (u.task == task) & (u.features == feat)].test_auroc.iloc[0]
            ax[0].axhline(o, color=col, ls=ls, lw=0.8, alpha=0.5)
    ax[0].set(xscale="log", xlabel="k (5% suppression)", ylabel="test AUROC",
              title="A  Model utility (thin lines: original data)")
    ax[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    # B: information loss
    for sup, col, lab in ((False, BLUE, "0% suppression"), (True, ORANGE, "5% suppression")):
        d = ks[ks.supp == sup].sort_values("k")
        ax[1].plot(d.k, d.loss_nue_norm, color=col, marker="o", label=lab)
    ax[1].set(xscale="log", xlabel="k", ylabel="non-uniform entropy (share of maximum)",
              title="B  Information loss", ylim=(0, 1))
    ax[1].legend(frameon=False)
    # C: re-identification risk
    o = s[s.config.str.startswith("original")]
    for sup, col, lab in ((False, BLUE, "0% suppression"), (True, ORANGE, "5% suppression")):
        d = ks[ks.supp == sup].sort_values("k")
        ax[2].plot(d.k, d.max_risk, color=col, marker="o", label=f"max risk, {lab}")
    ax[2].axhline(o.max_risk.iloc[0], color=GREY, lw=1, ls="--", label="max risk, original")
    ax[2].set(xscale="log", xlabel="k", ylabel="prosecutor re-identification risk",
              title="C  Re-identification risk (QIs)", ylim=(0, 1.05))
    ax[2].legend(fontsize=7, frameon=False)
    for a in ax:
        a.set_xticks([2, 5, 10, 20, 50])
        a.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.tight_layout()
    fig.savefig(out / "figures" / "01_k_anonymity_tradeoff.png", dpi=160)
    plt.close(fig)

    q, n = out / "scalability_qis.csv", out / "scalability_records.csv"
    if q.exists() and n.exists():
        q, n = pd.read_csv(q), pd.read_csv(n)
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        for (lab, d), col in zip(q.groupby("config", sort=False), (BLUE, ORANGE)):
            ax[0].plot(d.qis, d.norm_ms, color=col, marker="o", label=lab)
        ax[0].set(xlabel="number of quasi-identifiers", ylabel="ms per transformation per QI",
                  title="A  Normalized time vs search space")
        ax[0].legend(fontsize=7, frameon=False)
        for (lab, d), col in zip(n.groupby("config", sort=False), (BLUE, ORANGE)):
            ax[1].plot(d.records, d.seconds, color=col, marker="o", label=lab)
        ax[1].set_xscale("log")
        ax[1].set_xticks([2000, 4000, 8000, 16000, 32000])
        ax[1].xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax[1].set(xlabel="records (eICU demo resampled)", ylabel="seconds (432 transformations)",
                  title="B  Time vs number of records")
        ax[1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "figures" / "02_scalability.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    import sys
    make_figures(Path(sys.argv[1] if len(sys.argv) > 1 else "ARX/results"))
