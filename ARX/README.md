# ARX on eICU: reproduction of Prasser et al. (2014)

**Paper.** Prasser F, Kohlmayer F, Lautenschläger R, Kuhn KA. *ARX – A Comprehensive Tool for
Anonymizing Biomedical Data.* AMIA Annual Symposium Proceedings 2014: 984–993.

**What the paper is.** A tool paper. It describes ARX, a de-identification framework that

1. sorts attributes into identifying, quasi-identifying, sensitive and insensitive,
2. generalizes quasi-identifiers (QIs) with user-defined hierarchies (Figure 1),
3. searches the lattice of all generalization-level combinations for the
   **globally-optimal full-domain transformation** with **tuple suppression** under a limit,
4. supports k-anonymity, ℓ-diversity (distinct, entropy, recursive-(c,ℓ)), t-closeness
   (equal-distance and hierarchical-distance EMD) and δ-presence, in any combination,
5. scores transformations with information-loss metrics (height, precision, discernibility,
   non-uniform entropy, AECS), and
6. reports scalability: run time as the search space and the number of records grow (Figure 9).

The paper evaluates no prediction task and reports no accuracy numbers, so "reproducing" it
here means: implement the same anonymization method, apply it to eICU, report the paper's
metrics (information loss, transformations, run time), and add the group's metrics (privacy
risk and model AUROC/AUPRC) so ARX can be compared with the other methods in this repo.

## Results on the eICU demo (1,983 admissions, 5 hospitals)

Full tables: [`results/arx_configurations.csv`](results/arx_configurations.csv) (one row per
privacy model: optimum, suppression, information loss, risk) and
[`results/arx_utility.csv`](results/arx_utility.csv) (model utility). Figures in
[`results/figures/`](results/figures/).

### Privacy and information loss (optimum chosen by non-uniform entropy, as in Figure 8)

| Release | Suppressed | Classes | NUE loss¹ | Max re-id risk | Avg re-id success² | Records at risk >20 % | Homogeneous dx classes³ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original (no anonymization) | 0 | 749 | 0 | **1.000** | 0.378 | 48.4 % | 28.7 % |
| 2-anonymity, 5 % suppression | 76 | 231 | 0.257 | 0.500 | 0.116 | 14.0 % | 3.1 % |
| 5-anonymity (paper, Fig. 9a) | 0 | 25 | 0.593 | 0.200 | 0.013 | 0 % | 0 % |
| 5-anonymity, 5 % suppression | 44 | 78 | 0.413 | 0.200 | 0.039 | 0 % | 0 % |
| 10-anonymity, 5 % suppression | 33 | 36 | 0.505 | 0.091 | 0.018 | 0 % | 0 % |
| recursive-(5,4)-diversity, 5 % (Fig. 9b) | 71 | 62 | 0.443 | 0.250 | 0.031 | 0.4 % | 0 % |
| 0.2-closeness (Fig. 9c) | 0 | 5 | 0.888 | 0.034 | 0.003 | 0 % | 0 % |
| (0.05,0.15)-presence, 5 % (Fig. 9d)⁴ | 7 | 17 | 0.062 | 1.000 | 0.086 | 4.1 % | 2.0 % |
| 5-anonymity + 0.6-closeness, hier. (Fig. 8 example) | 0 | 25 | 0.593 | 0.200 | 0.013 | 0 % | 0 % |
| 5-anonymity + 0.2-closeness, hier., 5 % | 40 | 19 | 0.604 | 0.059 | 0.010 | 0 % | 0 % |

¹ share of the loss of suppressing every QI. ² prosecutor model: expected share of records an
attacker re-identifies (1/class size, suppressed records count as 0). ³ share of records whose
class has a single diagnosis group, i.e. attribute disclosure. ⁴ release = the 197 test
admissions, population = all 1,983; δ-presence limits membership disclosure, not identity, so
its re-identification risk stays high by design.

### Model utility on the anonymized release (logistic regression, QIs + 3,504 clinical features)

| Release | Mortality AUROC | Mortality AUPRC | Prolonged-LOS AUROC | Prolonged-LOS AUPRC |
|---|---:|---:|---:|---:|
| Original | 0.693 [0.54–0.84] | 0.288 | 0.743 [0.67–0.82] | 0.451 |
| 2-anonymity, 5 % suppression | 0.691 | 0.276 | 0.738 | 0.438 |
| 5-anonymity | 0.708 | 0.287 | 0.717 | 0.431 |
| 5-anonymity, 5 % suppression | 0.741 | 0.281 | 0.733 | 0.429 |
| 10-anonymity, 5 % suppression | 0.674 | 0.259 | 0.678 | 0.395 |
| recursive-(5,4)-diversity, 5 % | 0.676 | 0.256 | 0.684 | 0.404 |
| 0.2-closeness | 0.693 | 0.267 | 0.715 | 0.418 |
| 5-anonymity + 0.2-closeness, hier., 5 % | 0.702 | 0.273 | 0.698 | 0.405 |

Brackets: 95 % bootstrap CI on the pooled test set (197 admissions, 17 deaths, 53 prolonged
stays). `arx_utility.csv` also has the "QIs only" model, Brier scores and the mean
per-hospital AUROC/AUPRC (the number the Pfohl reproduction reports as `mean_test_auroc`).

### What the results say

* **ARX removes the demographic re-identification risk at a modest cost.** On the raw data
  48 % of admissions sit in a QI class of fewer than 5 and the maximum prosecutor risk is 1.
  5-anonymity caps it at 0.2; 10-anonymity with 5 % suppression at 0.09.
* **Suppression buys detail**, as the paper argues: at k = 5, allowing 5 % suppression cuts
  the information loss from 0.59 to 0.41 and keeps 78 instead of 25 classes.
* **Prediction barely changes for mortality; prolonged LOS loses up to 0.065 AUROC.** The
  thousands of clinical features carry most of the signal, so coarser demographics matter
  little. Mortality differences are inside the very wide CI (17 test deaths). With QIs only
  the models are close to chance anyway (AUROC 0.46–0.63), so the "QIs only" rows mostly show
  noise.
* **The big caveat: QI anonymization does not protect the clinical features.** In every
  anonymized release, 94–99 % of admissions are still unique on the full release (generalized QIs +
  the unchanged binary lab, medication, diagnosis and treatment features); 99.9 % on the raw
  data. An attacker who knows a few clinical events of a patient could still single them out.
  ARX's model treats those columns as insensitive, as the paper's workflow would, but for
  high-dimensional EHR data this is the method's main limitation (column
  `unique_with_clinical`).
* **Scalability** (`results/figures/02_scalability.png`): with monotonic 5-anonymity the
  Flash-style search checks 37 of 432 transformations; non-monotonic configurations
  (suppression with ℓ-diversity or δ-presence) must check all 432. Normalized time per
  transformation per QI falls as the search space grows (0.08 → 0.005 ms for 5-anonymity),
  the same pattern as the paper's Figure 9a/b. Run time grows roughly linearly with records.

## Data

Input is the cleaned eICU set the group shared as `pfohl.zip` (`pfohl/data_demo/`): the output
of `Pfohl/preprocess_eicu.py` (branch `mathu-Pfohl2019`) on the eICU-CRD **demo**:

| File | Content |
|---|---|
| `cohort.csv` | 1,983 hospital admissions, `adm`, `uniquepid`, `hospitalid`, `split` (1,591 train / 195 val / 197 test), `mortality` (7.5 %), `prolonged_los` (31.3 %) |
| `features.npz` | sparse binary matrix, 1,983 × 3,539 |
| `vocab.json` | column names: `age_bin`, `gender`, `ethnicity`, `unittype`, `admitsource` (one-hot), plus `lab_order`, `lab_result`, `med`, `dx`, `tx` |

The data is **not** committed. Patient-level outputs (`results/releases`, `results/predictions`)
are git-ignored.

### Attribute types (paper, Figure 4)

| Type | Attributes | Treatment |
|---|---|---|
| Identifying | `uniquepid`, `adm` | removed (`adm` is only an internal row key) |
| Quasi-identifying | `age_bin`, `gender`, `ethnicity`, `unittype`, `admitsource`, `hospitalid` | generalized |
| Sensitive | `dx_system` = organ system with the most diagnosis entries in the first 24 h | kept; used by ℓ-diversity and t-closeness |
| Insensitive | 3,504 binary lab / medication / diagnosis / treatment features | kept |
| Outcome | `mortality`, `prolonged_los` | kept |

### Hierarchies (saved in ARX's CSV format in `results/hierarchies/`)

| QI | Levels |
|---|---|
| age_bin | quartile 0–3 → {0–1, 2–3} → * |
| gender | value → * |
| ethnicity | value → {Caucasian, African American, Hispanic, Other/Unknown} → {Caucasian, Non-Caucasian} → * |
| unittype | value → {General, Cardiac, Neuro ICU} → * |
| admitsource | value → {Emergency, Surgery, Within hospital, External} → * |
| hospitalid | value → * |
| dx_system (sensitive, for hierarchical t-closeness) | system → {cardiopulmonary, neuro/trauma, infection/other medical, none} → * |

Missing values are a value of their own ("NA") until the top level, as ARX handles them.
Search space: 3 × 2 × 4 × 3 × 3 × 2 = 432 transformations.

## How to run

```bash
pip install -r ARX/requirements.txt          # Python 3.10+

# unzip the shared data anywhere outside git, e.g. ARX/data/ (git-ignored)
unzip pfohl.zip -d ARX/data

python ARX/run_arx_eicu.py --data ARX/data/pfohl/data_demo --out ARX/results
#   --metric nue|precision|height|dm|dm_star|aecs   utility metric that picks the optimum
#   --save-releases                                 also write the anonymized tables
#   --skip-scalability --repeats 3

python -m pytest ARX/tests -q                 # 10 unit tests
```

A full run takes about 3 minutes on a laptop CPU. Results are deterministic (fixed split, fixed
seeds); the scalability timings depend on the machine.

### Outputs

| File | Content |
|---|---|
| `results/arx_configurations.csv` | per privacy model: criteria, transformations, anonymous transformations, checked, seconds, optimum levels, suppressed records, classes, smallest class, information loss (raw and normalized: NUE, precision, height, DM, DM*, AECS), risk metrics |
| `results/arx_utility.csv` | per release × task × feature set: chosen C, validation AUROC, test AUROC with 95 % CI, AUPRC, Brier, mean per-hospital AUROC/AUPRC, change vs original |
| `results/lattices/*.csv` | the classified solution space of every configuration (ARX's "explore" view) |
| `results/scalability_qis.csv`, `scalability_records.csv` | Figure 9-style timings |
| `results/data_profile.json` | cohort size, outcome rates, QI cardinalities, search-space size |
| `results/figures/01_k_anonymity_tradeoff.png` | utility, information loss and risk vs k |
| `results/figures/02_scalability.png` | normalized time vs QIs; time vs records |

## Code

| File | What it does |
|---|---|
| `arx_eicu/hierarchy.py` | generalization hierarchies (interval, mapping, flat), ARX CSV export |
| `arx_eicu/criteria.py` | k-anonymity; distinct, entropy, recursive-(c,ℓ) diversity; equal- and hierarchical-distance t-closeness; δ-presence |
| `arx_eicu/anonymizer.py` | lattice, tuple suppression, global optimum, Flash-style pruning, information-loss metrics, applying a transformation |
| `arx_eicu/risk.py` | prosecutor re-identification risk, attribute disclosure |
| `arx_eicu/utility.py` | logistic regression on a release; AUROC, AUPRC, Brier, bootstrap CI |
| `arx_eicu/eicu.py` | loading the cleaned eICU set, attribute types, hierarchies |
| `run_arx_eicu.py` | all experiments |
| `plots.py` | figures |
| `tests/test_arx.py` | checks against brute force, criterion definitions and known EMD values |

## Assumptions and differences from the paper

1. **Re-implementation, not the ARX Java tool.** The method is rebuilt in Python so it fits the
   group's pipeline. Same lattice, same criteria definitions, same suppression rule, same
   optimum; the traversal is exhaustive for non-monotonic settings and a simplified Flash
   (binary search on paths + predictive tagging) for monotonic ones. Flash and this search
   return the same optimum (checked against brute force in the tests), but run times are not
   comparable with the paper's Java numbers. The hierarchy CSVs can be loaded into ARX itself
   to cross-check any configuration.
2. **Dataset and scale.** The paper's scalability study used IHIS (1.2 M records, 8 QIs, 12,960
   transformations). Here: eICU demo, 1,983 admissions, 6 QIs, 432 transformations. The
   "records" experiment upsamples the demo with replacement up to 16× (31,728 rows), which
   repeats records, so it measures run time only.
3. **Quasi-identifiers are limited by the cleaned extract.** Exact age, height, weight and
   admission times are not in it; age exists only as training-set quartiles. The finest age
   level is therefore the quartile.
4. **Sensitive attribute is derived.** The paper's example uses a diagnosis column. eICU has many
   diagnoses per stay, so `dx_system` is the organ system that appears most often in the first
   24 h (ties alphabetical; 445 admissions have none). Its hierarchy is our own grouping.
5. **Paper parameters reused where given:** 5-anonymity, recursive-(5,4)-diversity (read as
   c = 5, ℓ = 4), 0.2-closeness, (0.05,0.15)-presence, 0 % / 5 % suppression, and the Figure 8
   example (5-anonymity + 0.6-closeness with hierarchical EMD, no suppression, non-uniform
   entropy). The k, ℓ and t sweeps are our additions.
6. **δ-presence research subset** = the 197 test admissions (population = all 1,983). The paper
   does not say which subset it used. Classes with no subset records are treated as satisfied.
7. **Unit = admission, not patient.** 1,983 admissions belong to 1,691 patients. ARX assumes one
   record per person; repeat admissions make the true per-person risk somewhat higher.
8. **Utility model.** The paper has no prediction task. We use L2 logistic regression with C
   chosen on validation AUROC from {0.01, 0.1, 1, 10}, on the Pfohl features (no hospital
   column) and the Pfohl split, so the "original" row is the non-private baseline for this
   comparison. It is sklearn, not the Pfohl PyTorch/Adam model, so its numbers differ slightly
   from Pfohl's `central` row (prolonged LOS mean per-hospital AUROC: 0.757 here vs 0.714 there).
   Suppressed records stay in the training data with "*" in every QI, as in ARX output.
9. **Risk metrics** (prosecutor risk, attribute disclosure, uniqueness with clinical features)
   are not in the 2014 paper; they follow the risk model ARX added later and the group's
   privacy dimension.
10. **Memory use** (Figure 9, lower row) is not measured.

## Limitations

* Small test set: 17 deaths, so mortality AUROC CIs span about ±0.15 and most differences
  between releases are not significant.
* One fixed split (the Pfohl split); no repeated splits.
* The validation set has only 8 deaths, so C selection for mortality is noisy.
* Generalizing a handful of demographics leaves the 3,504 clinical features untouched; the
  release stays almost fully unique on them (see above). A real release would need those
  features treated as QIs too (e.g. ARX's high-dimensional or local-recoding methods) or a
  different privacy model (e.g. differential privacy, as in the Pfohl branch).
* Full eICU (200 k stays, 208 hospitals) would allow finer hierarchies (exact age, region,
  admission year) and a larger search space; the code runs unchanged on a full-eICU extract
  made with the same preprocessing.
