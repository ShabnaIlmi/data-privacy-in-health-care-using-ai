# Otoum & Nayak (2025): federated learning with differential privacy, reimplemented

CM4604 Research Trends, Group 12 — Era 5 (recent FL + DP frameworks). Implemented by Fathima Shabna Ilmi.

**Paper:** Y. Otoum and A. Nayak, "Differential Privacy-Driven Framework for Enhancing Heart Disease
Prediction", IEEE International Conference on Communications (ICC), 2025. arXiv:2504.18007.
Short form used in the report: *FL+DP (Otoum & Nayak, 2025)*.

The paper released no code, so the framework was rebuilt from its description. Hospitals train a shared
model with federated averaging (FedAvg), and differential privacy (DP) is added in two ways:

| Mechanism | Library | Where the noise goes |
|---|---|---|
| DP logistic regression (DP-LR) | IBM diffprivlib | into the fitted model (each site fits privately, the server averages the coefficients) |
| DP-SGD neural network | Opacus `make_private_with_epsilon` | into every training step (per-patient gradient clipping + Gaussian noise) |

Network: 5 layers (64-32-16-8-1), ReLU, dropout 0.2, sigmoid output; FedAvg over 25 rounds; Adam vs SGD.
DP settings: gradient clipping 1.0, δ = 1e-5, RDP accountant. Every experiment is repeated over 5 seeds.
A loss-threshold membership-inference attack (MIA) tests how much each model leaks about its training patients.

## Notebooks

All notebooks were run in Google Colab (CPU) and are saved with their outputs as evidence.

| Notebook | Data | Task | Privacy levels (ε) |
|---|---|---|---|
| `1_eICU_prolonged_stay.ipynb` | Shared group eICU setup, 5 regional sites | ICU stay > 7 days | 1.5, 4.5, 12, 45 |
| `2_eICU_mortality.ipynb` | Shared group eICU setup | In-hospital mortality | 1.5, 4.5, 12, 45 |
| `3_eICU_learning_rate_sensitivity.ipynb` | Shared group eICU setup | Stay > 7 days, DP network at lr 0.01 (Adam) / 0.05 (SGD) | 1.5, 4.5, 12, 45 |
| `4_Edinburgh.ipynb` | Edinburgh MI data (GLORE's dataset), 2 sites | Heart attack | 0.5, 1, 5, 10 |
| `5_UCI_Heart_Disease.ipynb` | UCI Heart Disease (the paper's data), 4 hospitals | Heart disease | 0.5, 1, 5, 10 |

The eICU ε values match the noise multipliers 5, 2, 1 and 0.5 used in the Pfohl run, so Era 4 and Era 5
are compared at similar privacy.

## Data

- **eICU Collaborative Research Database demo v2.0.1** (PhysioNet, open access). Uses the group's shared
  preprocessing (`Pfohl/preprocess_eicu.py`): 1,983 admissions, 3,539 binary features, the fixed
  1,591 / 195 / 197 train / validation / test split, 5 US-region sites. The data is embedded in the
  eICU notebooks, so they run without uploading anything.
- **UCI Heart Disease** (Janosi et al., 1988): 920 patients from 4 hospitals, 13 features (22 after encoding).
  Downloaded by the notebook.
- **Edinburgh myocardial infarction data** (Kennedy et al., 1996): 1,253 patients, 9 binary features,
  split at random into 2 sites. Downloaded by the notebook.

All scaling and imputation statistics are computed inside each site from its own training data.

Copies of all three datasets, exactly as used, are in [`data/`](data/) with their sources (see `data/README.md`).

## How to run

1. Open a notebook in Google Colab (File → Upload notebook).
2. Runtime → Run all. Step 1 installs pinned versions and restarts the session on purpose.
3. Run all again. Time on a Colab CPU: about 45 minutes per eICU notebook, 3 minutes for Edinburgh,
   8 minutes for UCI.
4. Step 13 saves 7 figures plus the per-seed and summary CSV files into a `plots_*` folder and zips it.

To run locally: `pip install -r requirements.txt`, then run the notebook in Jupyter.

## Results (mean ± sd over 5 seeds)

**eICU, stay > 7 days** (mean test AUROC across sites; no DP: centralised LR 0.757, federated LR 0.727)

| Model | ε ≈ 1.5 | 4.5 | 12 | 45 |
|---|---|---|---|---|
| DP-SGD network (Adam), lr 0.01 | 0.528 ± 0.030 | 0.556 ± 0.052 | 0.637 ± 0.075 | 0.704 ± 0.023 |
| DP-SGD network (Adam), lr 0.001 (paper) | 0.480 ± 0.036 | 0.477 ± 0.026 | 0.484 ± 0.039 | 0.483 ± 0.072 |
| DP-LR, top 300 features | 0.509 ± 0.071 | 0.513 ± 0.065 | 0.520 ± 0.052 | 0.561 ± 0.057 |
| DP-LR, all 3,539 features | 0.469 ± 0.057 | 0.477 ± 0.049 | 0.473 ± 0.055 | 0.488 ± 0.046 |

**eICU, mortality:** every private model stays between 0.48 and 0.58 (no DP: federated LR 0.774).

**UCI and Edinburgh** (pooled test AUROC)

| Model | UCI | Edinburgh |
|---|---|---|
| Federated LR, no DP | 0.841 ± 0.021 | 0.969 ± 0.010 |
| DP-LR, ε = 1 | 0.546 ± 0.157 | 0.883 ± 0.026 |
| DP-LR, ε = 10 | 0.628 ± 0.147 | 0.965 ± 0.013 |
| DP-SGD network (Adam), ε = 10 | 0.616 ± 0.088 | 0.890 ± 0.064 |

On UCI, DP-LR reached 55% accuracy at ε = 1, close to the paper's 47%; the paper's 85% for FL + DP was
not reached (best private accuracy 59%). Membership-inference AUC stayed between 0.48 and 0.58 for every
model on every dataset (0.5 = the attacker cannot tell members from non-members).

**Main finding:** where the noise goes decides the cost of privacy. DP-SGD (noise during training) recovers
on eICU once the learning rate is raised, while DP-LR (noise on the finished model) fails on 3,539 features
because the noise is spread across every weight, yet keeps 0.962 AUROC on Edinburgh's 9 features at ε = 5.

## Choices the paper did not specify

| Item | What we did |
|---|---|
| Layer sizes, clipping norm, δ, data split | Chosen by us (64-32-16-8-1, 1.0, 1e-5, 70/15/15 within each site; group split for eICU) |
| DP-LR intercept | Added as a constant feature, because diffprivlib's own intercept grew to about 1e16 on eICU |
| DP-LR on eICU | Also run on the 300 most common features |
| Learning rate | Paper's 0.001 kept; extra eICU run at 0.01 (Adam) / 0.05 (SGD), because at 0.001 the DP network did not learn |
| UCI Switzerland cholesterol | All missing at that hospital, so set to the mean after standardising |

## Folder contents

```
FL+DP-Otoum-Nayak-2025/
├── 1_eICU_prolonged_stay.ipynb
├── 2_eICU_mortality.ipynb
├── 3_eICU_learning_rate_sensitivity.ipynb
├── 4_Edinburgh.ipynb
├── 5_UCI_Heart_Disease.ipynb
├── requirements.txt
├── README.md
├── data/             eicu_demo/, uci_heart_disease/, edinburgh/ (+ sources in data/README.md)
└── plots/            7 figures + per-seed and summary CSVs per notebook (see plots/README.md)
```
