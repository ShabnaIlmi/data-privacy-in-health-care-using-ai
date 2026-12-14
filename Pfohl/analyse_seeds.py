
import json
from pathlib import Path
import pandas as pd

rows = []

METHODS = [
    "local",
    "central",
    "fedavg",
    "central_dp",
    "fed_dp_global",
    "fed_dp_local"
]

NON_DP = ["local", "central", "fedavg"]

for seed in range(5):

    main_path = (
        Path("Results/seeds")
        / f"seed_{seed}"
        / "prolonged_los_lr_summary.json"
    )

    local_path = (
        Path("Results/corrected_local_seeds")
        / f"seed_{seed}"
        / "prolonged_los_lr_summary.json"
    )

    if not main_path.exists():
        raise FileNotFoundError(main_path)

    if not local_path.exists():
        raise FileNotFoundError(local_path)

    with open(main_path) as f:
        main = json.load(f)

    with open(local_path) as f:
        local = json.load(f)

    corrected_path = (
    Path("Results/corrected_dp_seeds")
    / f"seed_{seed}"
    / "prolonged_los_lr_summary.json"
)

    with open(corrected_path) as f:
        corrected = json.load(f)

    main["central_dp"] = corrected["central_dp"]
    main["fed_dp_global"] = corrected["fed_dp_global"]
    main["fed_dp_local"] = local["fed_dp_local"]

    for method in METHODS:

        result = main[method]

        rows.append({
            "seed": seed,
            "method": method,
            "auroc": result.get("mean_test_auroc"),
            "auprc": result.get("mean_test_auprc"),
            "time": result.get("train_time_sec"),
            "epsilon": result.get("epsilon"),
            "eps_min": result.get("eps_min"),
            "eps_max": result.get("eps_max")
        })

df = pd.DataFrame(rows)

df.loc[
    df["method"].isin(NON_DP),
    ["epsilon", "eps_min", "eps_max"]
] = float("nan")

df.to_csv(
    "Results/multiple_seed_raw.csv",
    index=False
)

summary = df.groupby("method").agg(
    n_runs=("seed", "count"),
    auroc_mean=("auroc", "mean"),
    auroc_std=("auroc", "std"),
    auprc_mean=("auprc", "mean"),
    auprc_std=("auprc", "std"),
    time_mean=("time", "mean"),
    time_std=("time", "std"),
    epsilon_mean=("epsilon", "mean"),
    eps_min_mean=("eps_min", "mean"),
    eps_max_mean=("eps_max", "mean"),
    eps_max_observed=("eps_max", "max")
).reindex(METHODS).reset_index()

summary.to_csv(
    "Results/multiple_seed_summary.csv",
    index=False,
    na_rep="N/A"
)

summary["AUROC Mean +/- SD"] = summary.apply(
    lambda r: f"{r.auroc_mean:.4f} +/- {r.auroc_std:.4f}",
    axis=1
)

summary["AUPRC Mean +/- SD"] = summary.apply(
    lambda r: f"{r.auprc_mean:.4f} +/- {r.auprc_std:.4f}",
    axis=1
)

print("\nMULTIPLE-SEED RESULTS\n")

print(summary[[
    "method",
    "n_runs",
    "AUROC Mean +/- SD",
    "AUPRC Mean +/- SD"
]].to_string(index=False))

print("\nResults saved successfully.")
