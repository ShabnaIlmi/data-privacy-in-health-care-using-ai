# Datasets used in the Otoum & Nayak (2025) implementation

Copies of the exact data the five notebooks use, so the work can be checked without downloading anything.
The notebooks themselves do not need these files: the eICU notebooks have the data built in, and the
UCI and Edinburgh notebooks download it from the sources below.

| Folder | Used by | Contents | Source |
|---|---|---|---|
| `eicu_demo/` | notebooks 1, 2, 3 | `cohort.csv` (1,983 admissions: site, split, labels), `features.npz` (3,539 binary features, sparse), `vocab.json` (feature names) | The group's shared preprocessing (`Pfohl/preprocess_eicu.py`) of the eICU Collaborative Research Database **demo** v2.0.1, PhysioNet, open access. Same files as `Pfohl/data_demo/`. |
| `uci_heart_disease/` | notebook 5 | `processed.cleveland.data` (303), `processed.hungarian.data` (294), `processed.switzerland.data` (123), `processed.va.data` (200) = 920 patients; `heart-disease.names` (variable descriptions) | UCI Machine Learning Repository, Heart Disease data set (Janosi, Steinbrunn, Pfisterer & Detrano, 1988), unchanged. CC BY 4.0. |
| `edinburgh/` | notebook 4 | `edin.txt`: 1,253 patients, 9 binary features + outcome (1 = myocardial infarction) | Edinburgh MI data (Kennedy et al., 1996), 9-feature version used by GLORE (Wu et al., 2012), from github.com/kimandrik/idash2017 (`IDASH2017/data/edin.txt`), unchanged. md5 a0ff5dcdd5ecaefd25e8a8d759c130ad. |

## eICU files

- `cohort.csv` columns include `hospitalid` (sites 1–5 = Midwest, Northeast, South, Unknown, West),
  `split` (train / val / test: 1,591 / 195 / 197), `prolonged_los` (stay > 7 days, 31.3% positive) and
  `mortality` (7.5% positive).
- `features.npz` is a SciPy sparse matrix with one row per admission, in the same order as `cohort.csv`.
- The eICU demo contains no direct identifiers. Use of the full eICU database needs PhysioNet credentialing;
  the demo is open access.

## UCI notes

`?` marks a missing value. At the Switzerland hospital cholesterol is recorded as 0 for every patient, so the
notebook treats it as missing and sets it to the mean after standardising.
