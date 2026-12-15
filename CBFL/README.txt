CBFL on the open eICU demo (CM4604 Task 5) - with the group evaluation system
Code adapted from G2Lab/pcfbl (Elhussein & Gursoy 2023), which reimplements Huang et al. (2019).

DATA  eICU-CRD demo 2.0.1 (patient, medication, diagnosis, physicalExam)
      Same cleaning as the original code -> 476 patients, 38 ICU deaths, 109 hospitals
      grouped into 3 balanced clients (~158 patients, ~13 deaths each).
TASK  ICU mortality. Features: 1150 drugs, 251 diagnoses, 7 physio (first 48 h).

EVALUATION SYSTEM (share these 3 files with the group)
  make_splits.py   5 fixed train/test splits, 30% test per client, stratified by death.
                   Every split: 144 test patients, 12 deaths (4 per client). Used by ALL methods.
  code/eval_utils.py  every method uses these splits and saves patient-level predictions
                   (method, split, site, cluster, patientunitstayid, label, pred).
  evaluate.py      scores all methods on the same patients:
                   Utility  AUROC, AUPRC, Brier | Fairness  AUROC per client, worst client
                   Cost     rounds, MB sent, training time | Privacy  what leaves each client
OUTPUT  evaluation_table.csv, evaluation_per_split.csv, evaluation_per_client.csv

HOW TO RUN (any folder, any computer)
  pip install torch scikit-learn pandas joblib
  Put patient, medication, diagnosis, physicalExam (.csv.gz) in eicu/ inside this folder.
  Windows:      run_all.bat
  Mac/Linux:    ./run_all.sh
  Both run: prep_demo.py, make_splits.py, code/cbfl_server_autoencoder.py, centralsite.py,
  singlesite.py x3, server.py -mt avg, server.py -mt cbfl, evaluate.py (about 30-45 min).
  All paths are worked out from each script's own location, so no paths need editing.

CHANGES FROM THE ORIGINAL CODE
  paths relative to the project folder; clients started with the current Python and an argument
  list (works on Windows and with spaces in paths); model type passed to clients through an
  environment variable (Windows); old model files deleted with os.remove instead of rm; 3 clients; demo feature sizes; pandas-2 fix in server.py calc_weights;
  MIN_PATIENTS=10 training guard and empty-train-set fix in client_prediction.py;
  original "rerun if AUC <= 0.5" rule switched off so every run is reported;
  original random splits replaced by the shared fixed splits; predictions saved;
  5 repeats (one per split) instead of 100.
