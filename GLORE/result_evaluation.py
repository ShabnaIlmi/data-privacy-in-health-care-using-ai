import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "report_figures")

# (results folder, panel title, display names for site ids)
PANELS = [("eicu_los", "(a) eICU, prolonged stay > 7 days",
           {f"region{i}": f"Region {i}" for i in range(1, 6)}),
          ("uci", "(b) UCI Heart Disease",
           {"VA_LongBeach": "VA Long\nBeach"}),
          ("edinburgh", "(c) Edinburgh (GLORE data)",
           {"A": "Site A", "B": "Site B"})]

BLUE, ORANGE, GREY, FAIL = "#257de0", "#f47230", "#8a8a8a", "#6b6b6b"
OFF = 0.13                                   # horizontal offset GLORE / local per site

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
    "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 3, "ytick.major.size": 3,
})


def panel(ax, name, title, rename):
    t = pd.read_csv(os.path.join(RES, name, "2_performance", "test_by_site.csv"))
    pooled = t[t.site == "pooled"].iloc[0]
    t = t[t.site != "pooled"].reset_index(drop=True)
    x = np.arange(len(t))
    err = lambda a, lo, hi: np.vstack([np.nan_to_num(a - lo), np.nan_to_num(hi - a)])
    eb = dict(elinewidth=1, capsize=2.5, capthick=1, lw=0, zorder=3)

    ax.axhline(0.5, color=GREY, lw=0.9, zorder=1)
    ax.axhline(pooled.glore_auroc, color="black", lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.errorbar(x - OFF, t.glore_auroc,
                yerr=err(t.glore_auroc, t.glore_auroc_lo, t.glore_auroc_hi),
                fmt="o", ms=5, color=BLUE, **eb)
    ok = (t.local_status == "converged").to_numpy()
    ax.errorbar(x[ok] + OFF, t.local_auroc[ok],
                yerr=err(t.local_auroc, t.local_auroc_lo, t.local_auroc_hi)[:, ok],
                fmt="s", ms=4.5, color=ORANGE, **eb)
    ax.plot(x[~ok] + OFF, np.full((~ok).sum(), 0.08), "x", ms=6, mew=1.4, color=FAIL,
            zorder=3)

    ax.set_xticks(x, [f"{rename.get(s, s)}\n{e}/{n}" for s, n, e in
                      zip(t.site, t.n_test, t.n_test_pos)])
    ax.set_xlim(-0.6, len(t) - 0.4)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.set_title(title, fontweight="bold")
    ax.tick_params(top=True, right=True, labelsize=8.5)


def make():
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0), sharey=True,
                             gridspec_kw=dict(width_ratios=[5, 4, 2.6], wspace=0.08))
    for ax, (name, title, rename) in zip(axes, PANELS):
        panel(ax, name, title, rename)
    axes[0].set_ylabel("test AUROC")
    fig.supxlabel("hospital site  (test events / test admissions)", fontsize=9, y=0.17)

    handles = [
        Line2D([], [], color=BLUE, marker="o", ms=5, lw=1,
               label="GLORE (federated LR, all sites)"),
        Line2D([], [], color=ORANGE, marker="s", ms=4.5, lw=1,
               label="Local LR (site's own data only)"),
        Line2D([], [], color=FAIL, marker="x", ms=6, mew=1.4, lw=0,
               label="Local LR did not converge"),
        Line2D([], [], color="black", lw=1.2, ls=(0, (4, 3)), label="GLORE, all sites pooled"),
        Line2D([], [], color=GREY, lw=0.9, label="random guess"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, fancybox=False,
               edgecolor="#bdbdbd", fontsize=8.5, bbox_to_anchor=(0.5, -0.07),
               columnspacing=1.6, handlelength=2.2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.36)
    return fig


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig = make()
    for ext in ("pdf", "png"):
        path = os.path.join(OUT, f"glore_results.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print("saved", os.path.relpath(path, HERE))
    plt.close(fig)
