
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

out = Path("Results")
figures = out / "Figures"
figures.mkdir(exist_ok=True)

names = {
    "local": "Local",
    "central": "Centralised",
    "fedavg": "FedAvg",
    "central_dp": "Central DP",
    "fed_dp_global": "Fed DP Global",
    "fed_dp_local": "Fed DP Local"
}

# ==========================================
# FIGURE 1: PREDICTIVE PERFORMANCE
# ==========================================

df = pd.read_csv(
    out / "Table1_Predictive_Performance.csv"
)

labels = df["method"].map(names)
x = np.arange(len(df))
width = 0.35

plt.figure(figsize=(11, 6))

plt.bar(
    x - width / 2,
    df["auroc_mean"],
    width,
    yerr=df["auroc_std"],
    capsize=4,
    label="AUROC"
)

plt.bar(
    x + width / 2,
    df["auprc_mean"],
    width,
    yerr=df["auprc_std"],
    capsize=4,
    label="AUPRC"
)

plt.xticks(x, labels, rotation=20)
plt.ylabel("Mean predictive performance")
plt.title("Model Performance Across Five Seeds")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    figures / "01_Predictive_Performance.png",
    dpi=300
)

plt.close()

# ==========================================
# FIGURE 2: PRIVACY-UTILITY TRADE-OFF
# ==========================================

df = pd.read_csv(
    out / "Table2_Privacy_Utility.csv"
)

plt.figure(figsize=(8, 6))

if "auroc_mean" in df.columns:

    df = df.sort_values("eps_max_mean")

    plt.errorbar(
        df["eps_max_mean"],
        df["auroc_mean"],
        yerr=df["auroc_std"],
        marker="o",
        capsize=4,
        label="AUROC"
    )

    plt.errorbar(
        df["eps_max_mean"],
        df["auprc_mean"],
        yerr=df["auprc_std"],
        marker="s",
        capsize=4,
        label="AUPRC"
    )

    plt.xlabel(
        "Mean maximum reported epsilon"
    )

else:

    df = df.sort_values("eps_max")

    plt.plot(
        df["eps_max"],
        df["mean_test_auroc"],
        marker="o",
        label="AUROC"
    )

    plt.plot(
        df["eps_max"],
        df["mean_test_auprc"],
        marker="s",
        label="AUPRC"
    )

    plt.xlabel("Maximum reported epsilon")

plt.axhline(
    0.5,
    linestyle="--",
    label="Random AUROC baseline"
)

plt.xscale("log")
plt.ylabel("Predictive performance")
plt.title("Privacy-Utility Trade-off")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    figures / "02_Privacy_Utility.png",
    dpi=300
)

plt.close()

# ==========================================
# FIGURE 3: MEMBERSHIP INFERENCE ATTACK
# ==========================================

df = pd.read_csv(
    out / "Table3_Membership_Inference.csv"
)

df = df.sort_values("attack_auc")

plt.figure(figsize=(9, 5))

plt.barh(
    df["method"].map(names),
    df["attack_auc"]
)

plt.axvline(
    0.5,
    linestyle="--",
    label="Random attack baseline"
)

plt.xlim(0, 1)
plt.xlabel("Attack AUROC")
plt.title("Membership Inference Attack Evaluation")
plt.legend()
plt.tight_layout()

plt.savefig(
    figures / "03_Membership_Inference.png",
    dpi=300
)

plt.close()

# ==========================================
# FIGURE 4: COMPUTATIONAL COST
# ==========================================

df = pd.read_csv(
    out / "Table4_Computational_Cost.csv"
)

plt.figure(figsize=(10, 6))

plt.bar(
    df["method"].map(names),
    df["runtime_mean_sec"],
    yerr=df["runtime_std_sec"],
    capsize=4
)

plt.xticks(rotation=20)
plt.ylabel("Recorded experiment runtime (seconds)")
plt.title("Experimental Runtime Across Five Seeds")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    figures / "04_Computational_Cost.png",
    dpi=300
)

plt.close()

print("\nAll four graphs generated successfully.")

for path in figures.glob("*.png"):
    print(path)
