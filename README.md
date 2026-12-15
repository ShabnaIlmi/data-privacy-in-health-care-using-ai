# CBFL (Huang et al., 2019) - CM4604 Task 5

Huang L, Shea AL, Qian H, Masurkar A, Deng H, Liu D (2019). Patient clustering improves efficiency of
federated machine learning to predict mortality and hospital stay time using distributed electronic
medical records. *Journal of Biomedical Informatics* 99:103291.

Data: eICU-CRD demo 2.0.1 (open, PhysioNet), not included in this repo.
Download from https://physionet.org/content/eicu-crd-demo/2.0.1/

This folder has two parts.

## 1. Run A - replication (this folder, top level)

Original CBFL code adapted from G2Lab/pcfbl (Elhussein & Gursoy, 2023), which reimplements Huang et al.

- 476 ICU stays that meet the original inclusion rules (4+ drugs, 3+ ICD-9 diagnoses and all 7 vital-sign
  exams in the first 48 h, plus age/height/weight), ICU mortality, 3 virtual clients, 5 shared splits
- Compared with centralised, single-site and FedAvg on exactly the same test patients
- Result: all methods near chance (the demo is too small for this cohort)

How to run: put the 4 eICU files in `eicu/`, then `run_all.bat` (Windows) or `./run_all.sh` (Mac/Linux). See `README.txt`.
Results: `evaluation_table.csv`, `evaluation_per_client.csv`, `evaluation_per_split.csv`.

## 2. Run B - comparison on the shared setup (`runB_group_setup/`)

`cohort.csv` + `features.npz` built by `preprocess_eicu.py` (1,983 admissions, 3,539 features from the first 24 h),
5 US-region clients, 80/10/10 split, logistic regression, FedAvg and evaluation from `pfohl_fl_dp.py`.
Baselines on prolonged LOS: local 0.544, central 0.714, FedAvg 0.703.

| File / folder | What it is |
|---|---|
| `preprocess_eicu.py` | builds `data_demo/` from the eICU files |
| `pfohl_fl_dp.py` | data loading, baselines and evaluation |
| `cbfl_shared.py` | CBFL code |
| `run_runB.bat` | runs everything in order |
| `results_cbfl/` | first run, prolonged LOS and mortality |
| `results_k1/` | check: CBFL with 1 community = FedAvg (0.705 vs 0.703) |
| `sensitivity_plan.txt` | the 27 settings, written before running |
| `sensitivity_all_settings.csv` | every setting's result |

Headline setting (chosen on validation: K=2, 10 autoencoder rounds, noise 0.1), from `run_runB.bat` on Windows:

| Method | Prolonged LOS | Mortality |
|---|---|---|
| Local | 0.544 | 0.633 |
| Centralised | 0.714 | 0.684 |
| FedAvg | 0.703 | 0.568 |
| CBFL | 0.680 | 0.627 |

CBFL results vary with the random autoencoder initialisation and noise masks: the same setting gave
0.702 on Linux (sensitivity analysis) and 0.680 on Windows for prolonged LOS. The baselines are identical
on both. In the 27-setting sensitivity analysis, CBFL beat FedAvg on prolonged LOS in 2 of 27 settings,
neither of which would have been chosen on validation.

How to run (needs `patient`, `hospital`, `lab`, `medication`, `diagnosis`, `treatment` in `eicu/`):

```
pip install torch scikit-learn pandas scipy opacus
cd runB_group_setup
run_runB.bat
```

## Conclusion

The CBFL method was implemented faithfully and verified (K=1 check). On the eICU demo it did not reproduce the
paper's advantage over FedAvg on prolonged LOS (paper: 0.698 vs 0.690 on 28,000 patients). On mortality CBFL
scored higher than FedAvg (0.627 vs 0.568), but no client's difference was statistically significant. Performance fell as the number of
communities rose, consistent with each community model having too few patients.
