
from pathlib import Path
import pandas as pd

out = Path("Results")

sources = {
    "local": "Results/seeds/",
    "central": "Results/seeds/",
    "fedavg": "Results/seeds/",
    "central_dp": "Results/corrected_dp_seeds/",
    "fed_dp_global": "Results/corrected_dp_seeds/",
    "fed_dp_local": "Results/corrected_local_seeds/"
}

rows = []

for seed in range(5):

    df = pd.read_csv(
        out / f"mia_seed_{seed}.csv"
    )

    df["file"] = df["file"].str.replace(
        "\\", "/", regex=False
    )

    df = df[
        df.apply(
            lambda r: sources.get(
                r["method"], "INVALID"
            ) in r["file"],
            axis=1
        )
    ].copy()

    assert len(df) == 6
    assert set(df["method"]) == set(sources)

    df["seed"] = seed

    rows.append(df)

raw = pd.concat(rows, ignore_index=True)

assert len(raw) == 30

summary = raw.groupby("method").agg(
    n_runs=("seed", "nunique"),
    attack_auc_mean=("attack_auc", "mean"),
    attack_auc_std=("attack_auc", "std"),
    advantage_mean=("attack_advantage", "mean"),
    advantage_std=("attack_advantage", "std")
).reset_index()

assert summary["n_runs"].eq(5).all()

raw.to_csv(
    out / "mia_multiple_seed_raw.csv",
    index=False
)

summary.to_csv(
    out / "mia_multiple_seed_summary.csv",
    index=False,
    float_format="%.4f"
)

print("\nMULTIPLE-SEED MIA RESULTS\n")
print(summary.to_string(index=False))

print("\nAll MIA results saved successfully.")
