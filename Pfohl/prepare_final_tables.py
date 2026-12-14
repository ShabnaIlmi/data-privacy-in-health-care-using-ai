
from pathlib import Path
import pandas as pd

out = Path("Results")

# ==========================================
# TABLE 1: MULTIPLE-SEED PREDICTIVE PERFORMANCE
# ==========================================

main = pd.read_csv(
    out / "multiple_seed_summary.csv"
)

table1 = main[[
    "method",
    "n_runs",
    "auroc_mean",
    "auroc_std",
    "auprc_mean",
    "auprc_std"
]].copy()

table1.to_csv(
    out / "Table1_Predictive_Performance.csv",
    index=False,
    float_format="%.4f"
)

# ==========================================
# TABLE 2: PRIVACY-UTILITY TRADE-OFF
# ==========================================

noise_path = out / "noise_seed_summary.csv"

if noise_path.exists():

    table2 = pd.read_csv(noise_path)

    table2.to_csv(
        out / "Table2_Privacy_Utility.csv",
        index=False,
        float_format="%.4f"
    )

else:

    raw = pd.read_csv("all_results_summary.csv")

    table2 = raw[
        raw["folder"].str.startswith("final_eps_")
    ].copy()

    table2 = table2[[
        "hp_noise_multiplier",
        "eps_min",
        "eps_max",
        "mean_test_auroc",
        "mean_test_auprc"
    ]].sort_values("hp_noise_multiplier")

    table2.to_csv(
        out / "Table2_Privacy_Utility.csv",
        index=False,
        float_format="%.4f"
    )

# ==========================================
# TABLE 3: MEMBERSHIP INFERENCE
# ==========================================

mia = pd.read_csv(
    out / "mia_pfohl_updated.csv"
)

old_local_dp = (
    mia["method"].eq("fed_dp_local")
    &
    ~mia["file"].str.contains(
        "final_los_local_accounted_v2",
        regex=False
    )
)

mia = mia[~old_local_dp].copy()

table3 = mia[[
    "method",
    "n_members",
    "n_nonmembers",
    "attack_auc",
    "attack_advantage"
]].copy()

table3["evaluation"] = "Single seed"

table3.to_csv(
    out / "Table3_Membership_Inference.csv",
    index=False,
    float_format="%.4f"
)

# ==========================================
# TABLE 4: COMPUTATIONAL COST
# ==========================================

table4 = main[[
    "method",
    "time_mean",
    "time_std"
]].copy()

table4 = table4.rename(columns={
    "time_mean": "runtime_mean_sec",
    "time_std": "runtime_std_sec"
})

table4["note"] = (
    "Recorded experiment runtime; "
    "hyperparameter search budgets differ"
)

table4.to_csv(
    out / "Table4_Computational_Cost.csv",
    index=False,
    float_format="%.4f"
)

# ==========================================
# ADDITIONAL PRIVACY ACCOUNTING TABLE
# ==========================================

privacy = main[[
    "method",
    "epsilon_mean",
    "eps_min_mean",
    "eps_max_mean",
    "eps_max_observed"
]].copy()

privacy["delta"] = "1e-5"

non_dp = privacy["method"].isin(
    ["local", "central", "fedavg"]
)

privacy.loc[non_dp, "delta"] = float("nan")

privacy.to_csv(
    out / "Privacy_Accounting_Summary.csv",
    index=False,
    float_format="%.4f",
    na_rep="N/A"
)

print("\nAll final tables generated successfully.")

for path in sorted(out.glob("Table*.csv")):
    print(path)

print(out / "Privacy_Accounting_Summary.csv")
