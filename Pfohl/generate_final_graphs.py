
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


out = Path("Results")
figures = out / "Figures"
figures.mkdir(parents=True, exist_ok=True)

names = {
    "local": "Local",
    "central": "Centralised",
    "fedavg": "FedAvg",
    "central_dp": "Central DP",
    "fed_dp_global": "Fed DP Global",
    "fed_dp_local": "Fed DP Local"
}

method_order = list(names.keys())


def order_methods(df):

    df = df.copy()

    assert len(df) == 6
    assert set(df["method"]) == set(method_order)

    df["method"] = pd.Categorical(
        df["method"],
        categories=method_order,
        ordered=True
    )

    return df.sort_values("method").reset_index(drop=True)


# ==========================================
# FIGURE 1: PREDICTIVE PERFORMANCE
# ==========================================

df = pd.read_csv(
    out / "Table1_Predictive_Performance.csv"
)

df = order_methods(df)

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
plt.title("Model Performance Across Five Runs")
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

df = df.sort_values("eps_max_mean")

plt.figure(figsize=(8, 6))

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

for _, row in df.iterrows():

    plt.annotate(
        f"Noise={row['noise_multiplier']:g}",
        (
            row["eps_max_mean"],
            row["auroc_mean"]
        ),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=9
    )

plt.axhline(
    0.5,
    linestyle="--",
    label="Random AUROC baseline"
)

plt.xscale("log")
plt.xlabel("Mean maximum reported training epsilon")
plt.ylabel("Mean predictive performance")
plt.title("Privacy-Utility Trade-off Across Five Runs")
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    figures / "02_Privacy_Utility.png",
    dpi=300
)

plt.close()


# ==========================================
# FIGURE 3: FIVE-SEED MEMBERSHIP INFERENCE
# ==========================================

df = pd.read_csv(
    out / "Table3_Membership_Inference.csv"
)

df = order_methods(df)

assert df["n_runs"].eq(5).all()

plt.figure(figsize=(10, 6))

bars = plt.barh(
    df["method"].map(names),
    df["attack_auc_mean"],
    xerr=df["attack_auc_std"],
    capsize=4
)

plt.axvline(
    0.5,
    linestyle="--",
    label="Random discrimination baseline"
)

for bar, mean, sd in zip(
    bars,
    df["attack_auc_mean"],
    df["attack_auc_std"]
):

    plt.text(
        mean + sd + 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{mean:.3f}",
        va="center",
        fontsize=9
    )

plt.xlim(0, 1)
plt.xlabel("Mean attack AUROC")
plt.title(
    "Membership Inference Across Five Runs\n"
    "(Mean ± Standard Deviation)"
)

plt.gca().invert_yaxis()
plt.legend()
plt.grid(axis="x", alpha=0.3)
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

df = order_methods(df)

plt.figure(figsize=(10, 6))

plt.bar(
    df["method"].map(names),
    df["runtime_mean_sec"],
    yerr=df["runtime_std_sec"],
    capsize=4
)

plt.xticks(rotation=20)
plt.ylabel("Recorded experiment runtime (seconds)")

plt.title(
    "Experimental Runtime Across Five Runs\n"
    "(Hyperparameter Search Budgets Differ)"
)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    figures / "04_Computational_Cost.png",
    dpi=300
)

plt.close()


# ==========================================
# FIGURE 5: MEMBERSHIP INFERENCE ADVANTAGE
# ==========================================

df = pd.read_csv(
    out / "Table3_Membership_Inference.csv"
)

df = order_methods(df)

plt.figure(figsize=(10, 6))

bars = plt.barh(
    df["method"].map(names),
    df["advantage_mean"],
    xerr=df["advantage_std"],
    capsize=4
)

for bar, mean, sd in zip(
    bars,
    df["advantage_mean"],
    df["advantage_std"]
):

    plt.text(
        mean + sd + 0.008,
        bar.get_y() + bar.get_height() / 2,
        f"{mean:.3f}",
        va="center",
        fontsize=9
    )

plt.xlim(
    0,
    max(
        0.4,
        (
            df["advantage_mean"]
            + df["advantage_std"]
        ).max() + 0.07
    )
)

plt.xlabel("Mean attack advantage")

plt.title(
    "Membership Inference Attack Advantage\n"
    "(Mean ± Standard Deviation Across Five Runs)"
)

plt.gca().invert_yaxis()
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    figures / "05_Membership_Inference_Advantage.png",
    dpi=300
)

plt.close()


# ==========================================
# FINAL OUTPUT
# ==========================================

expected = [
    "01_Predictive_Performance.png",
    "02_Privacy_Utility.png",
    "03_Membership_Inference.png",
    "04_Computational_Cost.png",
    "05_Membership_Inference_Advantage.png"
]

for name in expected:
    assert (figures / name).exists()

print("\nAll five graphs generated successfully.")

for name in expected:
    print(figures / name)
