import glob, json, os
import pandas as pd

rows = []
for path in glob.glob("Results/final_*/*_summary.json"):    
    folder = os.path.basename(os.path.dirname(path))
    run = os.path.basename(path).replace("_summary.json", "")
    with open(path) as fh:
        s = json.load(fh)
    for method, v in s.items():
        if not isinstance(v, dict):
            continue
        hp = v.get("hyperparameters") or {}
        rows.append({
            "folder": folder, "run": run, "method": method,
            "mean_test_auroc": v.get("mean_test_auroc"),
            "mean_test_auprc": v.get("mean_test_auprc"),
            "train_time_sec": v.get("train_time_sec"),
            "improves_on_local": v.get("improves_on_local"),
            "significantly_better": v.get("significantly_better"),
            "epsilon": v.get("epsilon"),
            "eps_min": v.get("eps_min"), "eps_max": v.get("eps_max"),
            **{f"hp_{k}": val for k, val in hp.items()},
        })

df = pd.DataFrame(rows).sort_values(["run", "folder", "method"])
df.to_csv("all_results_summary.csv", index=False)
print(df[["folder", "run", "method", "mean_test_auroc", "epsilon", "eps_min", "eps_max"]].to_string(index=False))