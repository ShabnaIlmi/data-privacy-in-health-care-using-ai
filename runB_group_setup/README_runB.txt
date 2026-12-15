Run B: CBFL (Huang et al. 2019) on the shared eICU setup

FILES
  preprocess_eicu.py   builds data_demo/ (cohort.csv, features.npz, vocab.json) from eICU
  pfohl_fl_dp.py       data loading, baselines (local, central, FedAvg, DP) and evaluation
  cbfl_shared.py       CBFL, plus the baselines and evaluation from pfohl_fl_dp.py
  run_runB.bat         runs everything in order on Windows

SETUP
  1,983 admissions lasting at least 24 h, 3,539 binary features from the first 24 h
  (labs, medications, diagnoses, treatments, demographics), 5 US-region clients,
  80/10/10 train/val/test split by patient (seed 0), logistic regression,
  FedAvg with 1 local epoch per round for 30 rounds, settings chosen on validation AUROC,
  test AUROC with DeLong 95% CI and AUPRC. Main task prolonged LOS (> 7 days), second task mortality.

CBFL (cbfl_shared.py)
  1. federated denoising autoencoder (200-100-50-100-200, 5 local epochs, 20% masking by default)
  2. each client sends one average encoding; server k-means; each patient assigned to the nearest community
  3. one logistic regression per community, FedAvg weighted by community size

NEEDED eICU FILES (in ..\eicu)
  patient, hospital, lab, medication, diagnosis, treatment (.csv.gz)

HOW TO RUN (Windows, folder path without spaces)
  pip install torch scikit-learn pandas scipy opacus
  run_runB.bat
  (or the two python commands inside it; about 1-2 minutes in total)

RESULTS IN THIS FOLDER
  results_cbfl/                first run (K chosen from 2 and 3)
  results_k1/                  check: CBFL with K=1 equals FedAvg (0.705 vs 0.703)
  sensitivity_plan.txt         27 settings, written before running
  sensitivity_all_settings.csv every setting's result
  sens/                        per-setting outputs
  results_headline/             run_runB.bat output (K=2, 10 autoencoder rounds, noise 0.1, chosen on validation)
  Mean test AUROC (Windows run):
                 prolonged LOS   mortality
    Local            0.544         0.633
    Centralised      0.714         0.684
    FedAvg           0.703         0.568
    CBFL             0.680         0.627
  CBFL varies with random initialisation (same setting: 0.702 on Linux, 0.680 on Windows,
  prolonged LOS); the baselines are identical on both.
