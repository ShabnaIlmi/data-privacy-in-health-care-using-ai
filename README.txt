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

RUN ORDER
  python3 prep_demo.py <folder with the 4 csv.gz> <output folder>
  python3 make_splits.py
  cd code; python3 cbfl_server_autoencoder.py; cd ..
  ./run_all.sh        (centralised, single-site x3, FedAvg, CBFL; 5 splits each)
  python3 evaluate.py
(Edit the /home/claude/cbfl_demo/ paths in the .py files to your own folder.)

CHANGES FROM THE ORIGINAL CODE
  local paths; 3 clients; demo feature sizes; pandas-2 fix in server.py calc_weights;
  MIN_PATIENTS=10 training guard and empty-train-set fix in client_prediction.py;
  original "rerun if AUC <= 0.5" rule switched off so every run is reported;
  original random splits replaced by the shared fixed splits; predictions saved;
  5 repeats (one per split) instead of 100.
