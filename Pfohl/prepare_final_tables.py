
from pathlib import Path
import pandas as pd

out = Path("Results")

method_order = [
    "local",
    "central",
    "fedavg",
    "central_dp",
    "fed_dp_global",
    "fed_dp_local"
]


def order_methods(df):
    df = df.copy()

    assert len(df) == 6, "Expected exactly six methods"
    assert set(df["method"]) == set(method_order)

    df["method"] = pd.Categorical(
        df["method"],
        categories=method_order,
        ordered=True
    )

    return df.sort_values("method").reset_index(drop=True)


# ==========================================
# TABLE 1: MULTIPLE-SEED PREDICTIVE PERFORMANCE
# ==========================================

main = pd.read_csv(
    out / "multiple_seed_summary.csv"
)

main = order_methods(main)

assert main["n_runs"].eq(5).all(), (
    "Expected five runs for each learning method"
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

noise = pd.read_csv(
    out / "noise_seed_summary.csv"
)

assert len(noise) == 4

assert set(noise["noise_multiplier"]) == {
    0.5, 1.0, 2.0, 5.0
}

assert noise["n_runs"].eq(5).all(), (
    "Expected five runs per noise setting"
)

table2 = noise.sort_values(
    "noise_multiplier"
).copy()

table2.to_csv(
    out / "Table2_Privacy_Utility.csv",
    index=False,
    float_format="%.4f"
)


# ==========================================
# TABLE 3: FIVE-SEED MEMBERSHIP INFERENCE
# ==========================================

mia = pd.read_csv(
    out / "mia_multiple_seed_summary.csv"
)

mia = order_methods(mia)

assert mia["n_runs"].eq(5).all(), (
    "Expected five MIA runs per method"
)

table3 = mia[[
    "method",
    "n_runs",
    "attack_auc_mean",
    "attack_auc_std",
    "advantage_mean",
    "advantage_std"
]].copy()

table3["evaluation"] = "Five runs"

table3.to_csv(
    out / "Table3_Membership_Inference.csv",
    index=False,
    float_format="%.4f"
)

print("\nVerified five-seed MIA results:")
print(table3.to_string(index=False))


# ==========================================
# TABLE 4: COMPUTATIONAL COST
# ==========================================

table4 = main[[
    "method",
    "n_runs",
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
    "n_runs",
    "epsilon_mean",
    "eps_min_mean",
    "eps_max_mean",
    "eps_max_observed"
]].copy()

# Record the highest observed central DP epsilon
# directly from the five-run raw summary.

raw_path = out / "multiple_seed_raw.csv"

if raw_path.exists():

    raw = pd.read_csv(raw_path)

    if "epsilon" in raw.columns:

        central_eps = raw.loc[
            raw["method"].eq("central_dp"),
            "epsilon"
        ].dropna()

        if len(central_eps) == 5:

            privacy.loc[
                privacy["method"].eq("central_dp"),
                "eps_max_observed"
            ] = central_eps.max()

# Preserve scientific notation for delta

privacy["delta"] = "1e-5"

non_dp = privacy["method"].isin([
    "local",
    "central",
    "fedavg"
])

privacy.loc[non_dp, "delta"] = "N/A"

privacy["accounting_scope"] = (
    "Experimental training-stage estimate"
)

privacy.loc[
    privacy["method"].eq("central_dp"),
    "accounting_scope"
] = "Composed central DP candidate training trials"

privacy.loc[
    privacy["method"].eq("fed_dp_global"),
    "accounting_scope"
] = "Per-client composed DP candidate training trials"

privacy.loc[
    privacy["method"].eq("fed_dp_local"),
    "accounting_scope"
] = "Per-client clipping trials and federated training"

privacy.loc[
    non_dp,
    "accounting_scope"
] = "No finite DP guarantee established"

privacy.to_csv(
    out / "Privacy_Accounting_Summary.csv",
    index=False,
    float_format="%.4f",
    na_rep="N/A"
)


# ==========================================
# FINAL VERIFICATION
# ==========================================

assert len(table1) == 6
assert len(table2) == 4
assert len(table3) == 6
assert len(table4) == 6
assert len(privacy) == 6

print("\nAll final tables generated successfully.")

for path in sorted(out.glob("Table*.csv")):
    print(path)

print(out / "Privacy_Accounting_Summary.csv")

print("\nVerification:")
print("Predictive performance: 6 methods, 5 runs each")
print("Privacy-utility: 4 settings, 5 runs each")
print("Membership inference: 6 methods, 5 runs each")
print("Computational cost: 6 methods")
print("Privacy accounting: delta = 1e-5")
