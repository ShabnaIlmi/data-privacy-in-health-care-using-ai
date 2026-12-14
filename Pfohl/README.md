
# Pfohl et al. (2019) — Adapted Federated Learning and Differential Privacy Reproduction

## 1. Project Overview

This implementation reconstructs selected experimental approaches described in Pfohl, Dai and Heller (2019), *Federated and Differentially Private Learning for Electronic Health Records*, ML4H at NeurIPS 2019.

Original paper:
https://arxiv.org/abs/1911.05861

The implementation uses Python, PyTorch and Opacus to evaluate predictive performance, privacy-utility trade-offs, membership inference vulnerability and computational cost.

This is an adapted experimental reproduction rather than an exact replication or a formally verified production privacy system.


## 2. Dataset and Experimental Scope

The evaluation uses the eICU Collaborative Research Database Demo v2.0.1.

| Parameter | Description |
|---|---|
| Dataset | eICU-CRD Demo v2.0.1 |
| Eligible admissions | 1,983 |
| Binary features | 3,539 |
| Training admissions | 1,591 |
| Validation admissions | 195 |
| Testing admissions | 197 |
| Positive class | Approximately 31.3% |
| Federated clients | 5 regional clients |
| Prediction task | Prolonged hospital length of stay |
| Target | Hospital LOS greater than seven days |
| Prediction model | Logistic regression |
| Experimental repetitions | 5 |
| Model initialization seeds | 0, 1, 2, 3, 4 |

The prediction task uses clinical information available within the first 24 hours.

Features include laboratory orders and binned results, medication orders, diagnoses, treatments and demographic or admission attributes.

The five regional clients are Midwest, Northeast, South, Unknown and West.

These regional clients replace the original study's 31 individual hospital clients.

The same processed data split is used across the five experimental repetitions. Patients are grouped for splitting within each client, although cross-client patient overlap has not been independently ruled out.

Vocabulary and bin boundaries are derived from the training data.

Mortality prediction and multilayer perceptron models are supported by the implementation but are outside the scope of the reported final experiments.


## 3. Implemented Learning Methods

| Method | Description |
|---|---|
| Local | Independent model training at each client |
| Centralised | Training using pooled client data |
| FedAvg | Collaborative federated model training |
| Central DP | Centralised differentially private training |
| Fed DP Global | Federated DP with shared clipping and noise configuration |
| Fed DP Local | Federated DP with client-specific clipping selection |

The implementation uses gradient clipping, Gaussian noise injection and Rényi Differential Privacy accounting.

The DP training methods use Adam optimization with Opacus privacy mechanisms.


## 4. Project Files

| File | Purpose |
|---|---|
| preprocess_eicu.py | Cohort preparation and sparse feature extraction |
| pfohl_fl_dp.py | Main learning algorithms and privacy accounting |
| mia.py | Loss-based membership inference evaluation |
| analyse_seeds.py | Five-run predictive performance aggregation |
| analyse_noise_seeds.py | Five-run privacy-utility aggregation |
| analyse_mia_seeds.py | Five-run membership inference aggregation |
| prepare_final_tables.py | Generate final experimental tables |
| generate_final_graphs.py | Generate final experimental figures |
| test_empty_batch.py | Synthetic empty Poisson batch functional test |
| collect_results.py | Historical experiment collection |
| make_synthetic_eicu.py | Synthetic smoke-test dataset generation |
| requirements.txt | Package requirements |
| requirements-lock.txt | Recorded dependency versions |
| README.md | Project documentation |

The historical experiment collector is not the authoritative source of corrected final results.


## 5. Environment Setup

The recorded working environment uses:

- Python 3.14.2
- PyTorch 2.15.0
- Opacus 1.6.0
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib

Activate the existing environment in Windows PowerShell:

```powershell
.\.venv_new\Scripts\Activate.ps1
```

Verify the required imports:

```powershell
python -c "import torch, opacus, pandas, numpy, scipy, sklearn, matplotlib; print('Imports OK')"
```

Record exact package versions:

```powershell
python -m pip freeze > requirements-lock.txt
```

For a fresh environment, install compatible dependencies using the provided requirements files.

Cryptographically secure randomness is not enabled because a compatible torchcsprng binary was unavailable in the recorded environment.

Independent pseudorandom sampling and noise generators are used for experimental training. The model initialization seed does not fully determine the DP randomness.


## 6. Dataset Preparation

Obtain the eICU-CRD Demo dataset from PhysioNet under its applicable data-use conditions.

A suggested preprocessing command is:

```powershell
python preprocess_eicu.py --eicu "C:\path\to\eicu-demo" --out data_demo --client-by region --min-train-admissions 50 --seed 0
```

Verify the resulting cohort and feature counts before comparing results.

The original preprocessing invocation and raw dataset are not included in the final archive.

Do not overwrite the existing processed dataset unnecessarily.

Raw healthcare data and individual predictions should not be published unless their release is explicitly permitted.


## 7. Experimental Configuration

### Non-DP Methods

- Learning rates: 0.0001, 0.001 and 0.01
- Batch sizes: 64 and 256
- Training epochs or federated rounds: 30
- Validation-based model selection
- Unweighted FedAvg by default

### Central DP and Fed DP Global

- Learning rates: 0.0001, 0.001 and 0.01
- Batch sizes: 64 and 256
- Clipping norms: 0.1, 1.0 and 10.0
- Noise multipliers: 1.0 and 10.0
- Central DP epochs: 25
- Federated DP rounds: 10
- Privacy accountant: RDP
- Delta: 1e-5

### Fed DP Local

- Learning rate: 0.01
- Batch size: 64
- Noise multiplier: 1.0
- Candidate clipping norms: 0.1, 1.0 and 10.0
- Preliminary clipping-selection epochs: 10
- Final federated rounds: 10

### Privacy-Utility Sweep

- Noise multipliers: 0.5, 1.0, 2.0 and 5.0
- Clipping norm: 10.0
- Learning rate: 0.01
- Batch size: 64
- Federated rounds: 10
- Repetitions per noise setting: 5


## 8. Experimental Execution

The following commands are intended for a fresh experimental run.

They are not required when the archived experiments are already complete.

Important: the archived full results were generated before the latest empty-batch handling and expanded RDP order-range changes. The newer implementation has been smoke-tested separately.

Use the matching historical implementation when reproducing the archived experimental configuration. Running the latest implementation may produce different results.

Do not overwrite the archived results when evaluating a modified training implementation.


### 8.1 Non-DP Experiments

```powershell
foreach ($s in 0,1,2,3,4) {

    python pfohl_fl_dp.py --data data_demo --out "Results\seeds\seed_$s" --task prolonged_los --model lr --experiments local central fedavg --seed $s

    if ($LASTEXITCODE -ne 0) {
        throw "Non-DP experiment failed"
    }
}
```


### 8.2 Central and Global DP Experiments

```powershell
foreach ($s in 0,1,2,3,4) {

    python pfohl_fl_dp.py --data data_demo --out "Results\corrected_dp_seeds\seed_$s" --task prolonged_los --model lr --experiments central_dp fed_dp_global --dp-noise 1.0 10.0 --seed $s

    if ($LASTEXITCODE -ne 0) {
        throw "DP experiment failed"
    }
}
```


### 8.3 Local DP Experiments

```powershell
foreach ($s in 0,1,2,3,4) {

    python pfohl_fl_dp.py --data data_demo --out "Results\corrected_local_seeds\seed_$s" --task prolonged_los --model lr --experiments fed_dp_local --lr 0.01 --batch 64 --seed $s

    if ($LASTEXITCODE -ne 0) {
        throw "Local DP experiment failed"
    }
}
```


### 8.4 Privacy-Utility Experiments

```powershell
foreach ($s in 0,1,2,3,4) {

    foreach ($n in 0.5,1.0,2.0,5.0) {

        python pfohl_fl_dp.py --data data_demo --out "Results\corrected_noise_seeds\noise_$n\seed_$s" --task prolonged_los --model lr --experiments fed_dp_global --dp-noise $n --dp-clip 10.0 --lr 0.01 --batch 64 --seed $s

        if ($LASTEXITCODE -ne 0) {
            throw "Privacy-utility experiment failed"
        }
    }
}
```


## 9. Membership Inference Evaluation

A loss-based membership inference attack is evaluated across all five experimental repetitions.

Each evaluation uses 197 sampled training admissions and 197 test admissions per method.

The attack score is negative binary cross-entropy.

Attack advantage is the maximum difference between true positive rate and false positive rate across attack thresholds.

```powershell
foreach ($s in 0,1,2,3,4) {

    python mia.py `
    "Results\seeds\seed_$s\prolonged_los_lr_test_predictions.npz" `
    "Results\corrected_dp_seeds\seed_$s\prolonged_los_lr_test_predictions.npz" `
    "Results\corrected_local_seeds\seed_$s\prolonged_los_lr_test_predictions.npz" `
    --out "Results\mia_seed_$s.csv"

    if ($LASTEXITCODE -ne 0) {
        throw "MIA failed at seed $s"
    }
}
```

Aggregate the results:

```powershell
python analyse_mia_seeds.py
```

The aggregation script selects the appropriate corrected DP results and original non-DP results.

The final evaluation contains 30 method-level MIA observations across six learning methods.


## 10. Final Reporting Pipeline

```powershell
python analyse_seeds.py
python analyse_noise_seeds.py
python analyse_mia_seeds.py
python prepare_final_tables.py
python generate_final_graphs.py
```

Verify the final membership inference table:

```powershell
(Import-Csv Results\Table3_Membership_Inference.csv).Count
```

Expected result:

```text
6
```


## 11. Predictive Performance

The reported predictive metrics are macro-averaged across clients and summarized using mean and sample standard deviation over five experimental repetitions.

| Method | AUROC Mean ± SD | AUPRC Mean ± SD |
|---|---:|---:|
| Local | 0.5678 ± 0.0193 | 0.3844 ± 0.0266 |
| Centralised | 0.7138 ± 0.0116 | 0.5673 ± 0.0171 |
| FedAvg | 0.7105 ± 0.0131 | 0.5667 ± 0.0113 |
| Central DP | 0.6940 ± 0.0221 | 0.5418 ± 0.0259 |
| Fed DP Global | 0.6628 ± 0.0496 | 0.4876 ± 0.0473 |
| Fed DP Local | 0.6346 ± 0.0579 | 0.4769 ± 0.0648 |

Centralised learning achieves the highest observed mean predictive performance.

FedAvg achieves comparable observed mean performance without centralising the raw training data in its training algorithm.

The DP methods exhibit lower observed predictive performance, illustrating a privacy-utility trade-off under the evaluated configurations.

Differences in mean performance do not automatically establish statistical significance.


## 12. Privacy Accounting

The implementation uses Opacus Rényi Differential Privacy accounting with delta = 1e-5.

The main experiments compose recorded training histories across central and global DP candidate configurations.

Fed DP Local also includes the recorded training cost of preliminary client-specific clipping-selection trials.

| Method | Reported training-stage epsilon |
|---|---:|
| Local | N/A |
| Centralised | N/A |
| FedAvg | N/A |
| Central DP | 69.1369 |
| Fed DP Global | 76.8371–129.1510 |
| Fed DP Local | 18.0656–37.2481 |

The federated values represent ranges across regional clients.

The non-DP methods have no finite differential privacy guarantee established.

These values represent experimental training-stage accounting estimates, not cumulative privacy guarantees across all released models or results.

The privacy accounting summary CSV provides the corresponding run-level aggregated estimates.


## 13. Privacy-Utility Trade-off

| Noise | Maximum Reported Epsilon | AUROC Mean ± SD | AUPRC Mean ± SD |
|---|---:|---:|---:|
| 0.5 | 51.0281 | 0.7101 ± 0.0130 | 0.5290 ± 0.0460 |
| 1.0 | 16.5513 | 0.6570 ± 0.0371 | 0.4780 ± 0.0419 |
| 2.0 | 6.2284 | 0.5893 ± 0.0323 | 0.4313 ± 0.0323 |
| 5.0 | 2.0207 | 0.5491 ± 0.0857 | 0.4095 ± 0.0587 |

Increasing the noise multiplier reduces the reported training-stage epsilon estimates while decreasing mean predictive performance.

The noise sweep evaluates individual fixed configurations.

The main DP experiments include composed candidate-training costs.

Consequently, their epsilon estimates represent different accounting scopes and should not be directly compared as equivalent privacy guarantees.


## 14. Five-Run Membership Inference Results

| Method | Attack AUROC Mean ± SD | Attack Advantage Mean ± SD |
|---|---:|---:|
| Local | 0.6797 ± 0.0208 | 0.2690 ± 0.0313 |
| Centralised | 0.5937 ± 0.0140 | 0.1797 ± 0.0226 |
| FedAvg | 0.5583 ± 0.0164 | 0.1350 ± 0.0270 |
| Central DP | 0.5279 ± 0.0188 | 0.1117 ± 0.0283 |
| Fed DP Global | 0.4911 ± 0.0082 | 0.0761 ± 0.0251 |
| Fed DP Local | 0.4961 ± 0.0071 | 0.0832 ± 0.0237 |

Local learning exhibits the highest observed membership inference discrimination.

The federated DP methods achieve attack AUROC values close to the random-discrimination baseline of 0.5 for the evaluated attack.

An attack AUROC below 0.5 may also indicate reversed discrimination.

These results do not prove the absence of privacy leakage and do not establish a formal differential privacy guarantee.

The evaluation considers one loss-based attack and assumes access to prediction probabilities and labels.


## 15. Implementation Testing

The latest implementation includes:

- Independent sampling generators.
- Independent DP noise generators.
- Central DP candidate-training composition.
- Global DP candidate-training composition.
- Local clipping-selection training composition.
- Expanded RDP order-range implementation.
- Explicit empty Poisson batch handling.
- Five-run membership inference evaluation.

### Empty Poisson Batch Test

```powershell
python test_empty_batch.py
```

Observed test output:

```text
Empty Poisson batches processed: 1
Empty batch test PASSED
Accounted steps: 1
Epsilon: 2.3412614446798665
```

The test verifies that a synthetic empty batch completes an optimizer step, updates the privacy accountant and maintains finite model parameters.

### Integration Test

```powershell
python pfohl_fl_dp.py --data data_demo --out Results\empty_batch_test --task prolonged_los --model lr --experiments central_dp fed_dp_global fed_dp_local --quick
```

All three DP methods completed the quick integration test.

The latest empty-batch and RDP order-range changes have been tested separately from the archived full experiments.

The reported full experimental results correspond to the earlier training implementation. They must not be presented as results generated after these latest modifications.

Functional testing does not constitute a mathematical verification of differential privacy.


## 16. Experimental Outputs

### Final Tables

- Results/Table1_Predictive_Performance.csv
- Results/Table2_Privacy_Utility.csv
- Results/Table3_Membership_Inference.csv
- Results/Table4_Computational_Cost.csv
- Results/Privacy_Accounting_Summary.csv

### Final Figures

- Results/Figures/01_Predictive_Performance.png
- Results/Figures/02_Privacy_Utility.png
- Results/Figures/03_Membership_Inference.png
- Results/Figures/04_Computational_Cost.png
- Results/Figures/05_Membership_Inference_Advantage.png

All figures are generated at 300 DPI.

Error bars represent sample standard deviation across five repetitions.


## 17. Research Limitations

### Dataset and Generalisability

The eICU demo cohort is substantially smaller than the full cohort used in the original study.

Regional clients replace individual hospitals.

Only prolonged LOS prediction using logistic regression is included in the final evaluation.

The same processed data split is used across the five repetitions. Consequently, the standard deviations measure experimental run variation rather than independent population or data-split uncertainty.


### Privacy Accounting

The reported epsilon values represent experimental training-stage privacy accounting estimates.

Although the recorded training costs of candidate configurations are included, private preprocessing, validation-based selection, data-dependent sampling parameters and composition across repeated releases have not been fully accounted for.

The expanded RDP order range is a tested implementation improvement rather than the source of the archived full experimental estimates.

The original RDP search-range warnings suggest that tighter estimates may be possible.


### Secure Randomness

Cryptographically secure randomness is not enabled because a compatible torchcsprng binary was unavailable in the working environment.

Independent pseudorandom generators reduce deterministic randomness reuse but do not provide cryptographic assurance.


### Empty Poisson Batches

The archived experiments used an earlier training loop that skipped empty Poisson batches.

The latest implementation processes empty batches using a differentiable zero loss and an optimizer step.

The corrected implementation passed a synthetic functional test and a quick integration test.

Its mathematical privacy properties have not been independently verified, and the archived full experiments have not been regenerated using this correction.


### Patient-Level Privacy

The unit of training is an admission.

Patient-level contribution bounding and privacy accounting have not been established.


### Membership Inference

Membership inference evaluates one loss-based attack using the archived predictions.

Five-run evaluation improves the assessment of variation across experimental repetitions but does not establish resistance to all attacks.


### Computational Cost

Recorded runtimes include hyperparameter searches and training.

Different learning methods use different search budgets.

The runtime measurements are therefore experimental execution costs rather than controlled per-model computational costs or real-world network communication measurements.


### Formal End-to-End Privacy

The implementation incorporates gradient clipping, Gaussian noise injection and RDP accounting.

However, secure randomness, private preprocessing, private validation, patient-level contribution bounds and accounting across repeated releases remain unresolved.

Therefore, a formal end-to-end differential privacy guarantee is not established.


## 18. Responsible Data Release

The following should not be included in a public repository unless explicitly permitted:

- Raw healthcare datasets.
- Processed individual-level cohort files.
- Individual training and testing predictions.
- Individual labels.
- Prediction NPZ files.
- Virtual environments.
- Temporary files and Python caches.

Publish permitted aggregate experimental tables, figures, source code and documentation.

A .gitignore file should be used to exclude restricted data and unnecessary generated files.


## 19. Conclusion

The adapted experimental reproduction demonstrates the predictive benefits of collaborative federated learning and investigates the trade-off between differential privacy accounting and predictive performance.

The results indicate that increasing the noise multiplier reduces reported training-stage privacy estimates at the expense of predictive utility.

The five-run membership inference evaluation also shows lower observed attack discrimination for the DP approaches.

These findings provide experimental evidence concerning privacy-utility trade-offs but do not establish a formal end-to-end differential privacy guarantee.


## Reference

Pfohl, S. R., Dai, A. M., and Heller, K. (2019).
Federated and Differentially Private Learning for Electronic Health Records.
ML4H at NeurIPS 2019.
arXiv:1911.05861.

https://arxiv.org/abs/1911.05861
