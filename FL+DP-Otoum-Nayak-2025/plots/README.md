# Plots: Otoum & Nayak (2025) reimplementation

Every figure here was produced by Step 13 of the matching notebook, run in Google Colab on 15 Dec 2026
(5 seeds each). Each folder also holds the per-seed results and the mean ± sd summary as CSV.

| Folder | Notebook | Data |
|---|---|---|
| `plots_eicu_prolonged_stay` | `1_eICU_prolonged_stay.ipynb` | Shared eICU setup, stay > 7 days, 5 regional sites |
| `plots_eicu_mortality` | `2_eICU_mortality.ipynb` | Shared eICU setup, in-hospital mortality |
| `plots_eicu_lr_sensitivity` | `3_eICU_learning_rate_sensitivity.ipynb` | eICU stay > 7 days, DP network at lr 0.01 (Adam) / 0.05 (SGD) |
| `plots_edinburgh` | `4_Edinburgh.ipynb` | Edinburgh MI data (GLORE's dataset), 2 sites |
| `plots_uci_heart_disease` | `5_UCI_Heart_Disease.ipynb` | UCI Heart Disease (the paper's data), 4 hospitals |

Figures in each folder:

1. Main metric vs privacy budget ε (mean site AUROC for eICU, pooled AUROC otherwise)
2. AUPRC vs ε
3. Accuracy vs ε (balanced accuracy for eICU)
4. Lowest single-site AUROC vs ε
5. Membership-inference attack AUC vs ε (0.5 = attacker cannot tell)
6. Per-site AUROC heatmap (no DP, smallest ε, largest ε)
7. Models without differential privacy, side by side
