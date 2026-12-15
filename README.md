# Data Privacy in Healthcare AI

CM4604 Research Trends coursework, Group 12 (IIT / Robert Gordon University).

This repository holds five implementations that trace how privacy-preserving machine learning for healthcare has developed, from data anonymisation to federated learning with differential privacy. The eICU implementations use the same shared dataset, split and evaluation, so their results can be compared directly.

| Folder | Approach | Year |
|---|---|---|
| `ARX` | Data anonymisation (k-anonymity, ℓ-diversity, t-closeness), Prasser et al. | 2014 |
| `GLORE` | Privacy-preserving distributed logistic regression, Wu et al. | 2012 |
| `CBFL` | Community-based federated learning, Huang et al. | 2019 |
| `Pfohl` | Federated learning with differential privacy (DP-SGD), Pfohl et al. | 2019 |
| `FL+DP-Otoum-Nayak-2025` | Federated learning with differential privacy (diffprivlib and Opacus), Otoum & Nayak | 2025 |

## Data

- eICU Collaborative Research Database demo v2.0.1 (PhysioNet, open access)
- UCI Heart Disease and the Edinburgh myocardial infarction data (GLORE and Otoum & Nayak implementations)

## Team

Mathusha Kannathasan, Shaithra Vilvarashah, Hirushi Ariyapala, Nawfel Asjath Ahameth, Fathima Shabna Ilmi
