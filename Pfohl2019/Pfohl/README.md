# Reproduction: Pfohl, Dai & Heller (2019)

**"Federated and Differentially Private Learning for Electronic Health Records"**
ML4H workshop at NeurIPS 2019, arXiv:1911.05861.

The authors released no code. This code rebuilds the paper's method from its text,
using PyTorch and Opacus. The authors credit TensorFlow Privacy, so their own code
was most likely TensorFlow. If you use this, describe it as a reproduction from the
paper's description.

## Files

| File | What it does |
|---|---|
| `preprocess_eicu.py` | eICU tables → cohort, labels, binary feature matrix, 80/10/10 patient split per hospital |
| `pfohl_fl_dp.py` | All six experiments, DeLong CIs, ε accounting, results tables and the Figure 1 plot |
| `make_synthetic_eicu.py` | Fake eICU-format tables, only for checking that the pipeline runs |
| `requirements.txt` | Python packages |

## Run

```bash
pip install -r requirements.txt

# 1. Build the cohort (full eICU: keep the paper's threshold of 1000)
python preprocess_eicu.py --eicu /path/to/eicu-crd/2.0 --out data

#    eICU demo: no hospital has 1000 training admissions, so lower the threshold
python preprocess_eicu.py --eicu /path/to/eicu-crd-demo/2.0.1 --out data_demo --min-train-admissions 50

# 2. Run the experiments: 2 tasks × 2 models, as in the paper
for task in mortality prolonged_los; do
  for model in lr mlp; do
    python pfohl_fl_dp.py --data data --out results --task $task --model $model
  done
done

# Quick smoke test (tiny grids, a few epochs)
python pfohl_fl_dp.py --data data --out results_quick --task mortality --model lr --quick
```

Single experiments: `--experiments local central fedavg` (Table 1), `--experiments central_dp` (Figure 1),
`--experiments fed_dp_local` (Table S1).

## Outputs (per task and model, in `--out`)

- `<task>_<model>_results.csv`: one row per hospital, laid out like Table 1 and Table S1. It has the test AUROC with a 95% DeLong CI for every experiment, each method's AUROC minus the local AUROC with a paired DeLong CI and p-value, a significance flag, and for federated runs the best round, validation AUROC, and ε at that round and at the end.
- `<task>_<model>_summary.json`: the chosen hyperparameters, mean test AUROC, how many hospitals improve on local (overall and significantly), and the ε range.
- `<task>_<model>_central_dp_curves.csv` and `_fig1.png`: validation AUROC and ε per epoch for central DP-SGD.
- `<task>_<model>_test_predictions.npz`: every test prediction, so you can redo statistics without retraining.

## Paper → code

| From the paper | In the code |
|---|---|
| eICU-CRD, prediction 24 h into admissions lasting ≥ 24 h | `load_cohort` (`los_min >= 1440`) |
| Mortality = dies during the rest of the admission | `hospitaldischargestatus == 'Expired'` |
| Prolonged LOS = admission longer than 7 days | `los_min > 7*1440` |
| Binary features from lab orders, lab results (3 bins), medication orders, diagnoses, active treatments, age (4 bins), gender, ethnicity, unit type, admission source, recorded before 24 h | `build` in `preprocess_eicu.py` |
| Split by hospital, then 80/10/10 by patient | `load_cohort` |
| Keep hospitals with > 1000 training admissions (31 hospitals, 65,509 admissions) | `--min-train-admissions 1000` |
| Logistic regression and a one-hidden-layer feedforward net | `Net`, `--model lr / mlp` |
| Adam; grid over learning rate, batch size and hidden size; select by validation AUROC | `fit`, `grid` |
| Local / centralised / FedAvg baselines | `run_local`, `run_central`, `run_fedavg` |
| FedAvg: one local epoch per round, average across all hospitals, each hospital keeps its best-validation round, global hyperparameters chosen by mean local validation AUROC | `federated`, `run_fedavg` |
| DP-SGD with σ/S and S in {0.1, 1, 10}, δ = 1e-5 | `make_private`, `--dp-noise`, `--dp-clip` |
| Central DP, 25 epochs; Figure 1 at σ/S = 1, S = 10 | `run_central_dp`, `--dp-epochs 25` |
| Federated DP with fixed global DP hyperparameters | `run_fed_dp_global` |
| Federated DP with local S per hospital: σ/S = 1, S chosen from {0.1, 1, 10} by local AUROC after 10 non-collaborative epochs, then 10 rounds | `run_fed_dp_local` |
| Test AUROC CIs and CIs of differences by DeLong's method | `delong`, `auc_ci`, `diff_ci` |

## What the paper does not say (assumptions; every one is an option)

1. **Grid values.** The paper names which hyperparameters were searched but not their values. Defaults: lr {1e-4, 1e-3, 1e-2}, batch size {64, 256}, hidden size {64, 256}.
2. **Number of epochs and rounds without DP.** Defaults: 30 epochs and 30 rounds, keeping the epoch or round with the best validation AUROC.
3. **FedAvg weighting.** The paper only says weights are averaged across hospitals, so the default is an unweighted mean. `--weighted` weights by training size, as in McMahan et al.
4. **Optimiser state in FedAvg.** Adam's state is reset every round, as TensorFlow Federated does.
5. **Optimiser inside DP-SGD.** The paper doesn't name it, so the code uses DP-Adam.
6. **Privacy accountant.** The paper doesn't say which one produced its ε values. The code uses Opacus's RDP accountant with Poisson sampling. Each hospital's ε counts every local DP step it took across all rounds.
7. **ε for the local-S variant** covers only the 10 federated rounds. It leaves out the 10 epochs used to choose S, because the paper doesn't say whether they count. A strict accounting would add them.
8. **lr, batch and hidden size for the local-S variant.** Not given; the code uses the first value of each grid.
9. **Bin edges.** Not given. Labs use per-lab tertiles and age uses quartiles, both computed on training admissions.
10. **Vocabulary.** Every feature seen in at least `--min-count` training admissions (default 1).
11. **Multiple ICU stays in one admission.** Unit type and admission source come from the first unit stay. Events from all unit stays are pooled on a clock that starts at hospital admission.
12. **Cancelled medication orders** are excluded.
13. **"Relative difference" in Table 1** is reported as an absolute AUROC difference from local, with a DeLong CI.

## Numbers to compare against (from the paper)

- Cohort: 31 hospitals, 65,509 admissions, 7.3% mortality, 34.4% prolonged LOS.
- Central DP with σ/S = 1 and S = 10 reaches ε ≈ 1 with a modest drop in validation AUROC: 0.763 → 0.73 for prolonged LOS and 0.876 → 0.832 for mortality.
- Without DP, central and federated training improve on local training for some hospitals, but most differences are not significant.
- Federated DP often performs poorly, worst for mortality, and per-hospital ε ranges from under 1 to over 20.

## Tested

The full pipeline was run on synthetic eICU-format tables and on a synthetic dataset with a known signal. Every experiment ran end to end, and the expected pattern appeared: central > FedAvg > local, DP lowers AUROC, and federated DP is the hardest. The DeLong AUROCs match `sklearn.metrics.roc_auc_score`. It has not yet been run on real eICU data.
