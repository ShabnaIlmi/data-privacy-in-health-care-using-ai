
import json
from pathlib import Path
import pandas as pd

rows = []

root = Path("Results/corrected_noise_seeds")

for path in root.glob("noise_*/seed_*/*_summary.json"):

    noise = float(
        path.parent.parent.name.split("_")[1]
    )

    seed = int(
        path.parent.name.split("_")[1]
    )

    with open(path) as f:
        data = json.load(f)

    result = data["fed_dp_global"]

    rows.append({
        "noise_multiplier": noise,
        "seed": seed,
        "auroc": result["mean_test_auroc"],
        "auprc": result["mean_test_auprc"],
        "eps_min": result["eps_min"],
        "eps_max": result["eps_max"]
    })

df = pd.DataFrame(rows)

expected = {
    (noise, seed)
    for noise in [0.5, 1.0, 2.0, 5.0]
    for seed in range(5)
}

actual = set(
    zip(df["noise_multiplier"], df["seed"])
) if not df.empty else set()

if actual != expected or len(df) != 20:
    raise ValueError(
        "Missing or duplicated noise experiments."
    )

summary = df.groupby("noise_multiplier").agg(
    n_runs=("seed", "count"),
    auroc_mean=("auroc", "mean"),
    auroc_std=("auroc", "std"),
    auprc_mean=("auprc", "mean"),
    auprc_std=("auprc", "std"),
    eps_min_mean=("eps_min", "mean"),
    eps_max_mean=("eps_max", "mean"),
    eps_max_observed=("eps_max", "max")
).reset_index()

df.to_csv(
    "Results/noise_seed_raw.csv",
    index=False
)

summary.to_csv(
    "Results/noise_seed_summary.csv",
    index=False
)

print(summary.round(4).to_string(index=False))
