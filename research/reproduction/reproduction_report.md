# Phase 2 Baseline Reproduction Report

**Target Specification:** 9 Weka-equivalent classifiers from Bobade & Puri (IEEE ICMLAS 2025, `10.1109/ICMLAS64557.2025.10968410`) evaluated on 7 canonical NASA/PROMISE static-metric datasets (`jm1`, `kc1`, `kc2`, `mw1`, `pc1`, `pc3`, `pc4`; 18,049 raw modules).
**Script:** [reproduce_baseline.py](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/experiments/reproduce_baseline.py)
**Frozen Output:** [baseline_results.csv](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/research/reproduction/baseline_results.csv) (378 model-regime-seed evaluations across 3 seeds × 5-fold stratified CV).

## Aggregate Results (Mean Across 7 NASA/PROMISE Datasets, 3 Seeds × 5-Fold CV)

### Regime A: `uncleaned_leaky` (Raw Data + Pre-Split Scaling/MI/SMOTE)
| Model | Accuracy | ROC-AUC | PR-AUC | F1 | MCC | Brier | Recall@20%LOC | Popt20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RandomForest | 0.9073 | 0.9636 | 0.9609 | 0.9095 | 0.8162 | 0.0708 | 0.4017 | 0.7032 |
| LazyIBK_KNN | 0.8553 | 0.9242 | 0.8870 | 0.8673 | 0.7233 | 0.1069 | 0.5379 | 0.9184 |
| J48_DecisionTree | 0.8383 | 0.8737 | 0.8422 | 0.8368 | 0.6786 | 0.1245 | 0.4323 | 0.7817 |
| SVM_RBF | 0.7751 | 0.8446 | 0.8210 | 0.7726 | 0.5545 | 0.1551 | 0.3029 | 0.5039 |
| LogisticRegression | 0.7541 | 0.8290 | 0.8111 | 0.7420 | 0.5116 | 0.1676 | 0.2129 | 0.3467 |
| MLP | 0.7443 | 0.8141 | 0.8051 | 0.7377 | 0.4956 | 0.1788 | 0.2138 | 0.3464 |
| NaiveBayes | 0.6495 | 0.7781 | 0.7693 | 0.5591 | 0.3437 | 0.3321 | 0.2085 | 0.4212 |
| DecisionStump | 0.7486 | 0.7486 | 0.6790 | 0.7696 | 0.5219 | 0.1791 | 0.5303 | 0.8079 |
| ZeroR | 0.4993 | 0.5000 | 0.5000 | 0.1711 | 0.0000 | 0.5007 | 0.3451 | 0.3148 |

### Regime B: `sanitized` (Shepperd-Cleaned + Strictly In-Fold Pipeline)
| Model | Accuracy | ROC-AUC | PR-AUC | F1 | MCC | Brier | Recall@20%LOC | Popt20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression | **0.8604** | **0.7991** | **0.4859** | 0.3217 | **0.3167** | **0.1052** | 0.2604 | 0.2030 |
| RandomForest | 0.8484 | 0.7901 | 0.4720 | 0.3448 | 0.2949 | 0.1094 | 0.2993 | 0.2452 |
| NaiveBayes | 0.7638 | 0.7561 | 0.4132 | **0.3519** | 0.2682 | 0.2139 | 0.2071 | 0.1710 |
| LazyIBK_KNN | 0.8405 | 0.7289 | 0.3588 | 0.3321 | 0.2658 | 0.1205 | 0.3025 | 0.2461 |
| SVM_RBF | 0.8572 | 0.7183 | 0.4606 | 0.2317 | 0.2384 | 0.1120 | 0.2592 | 0.2351 |
| J48_DecisionTree | 0.8309 | 0.6969 | 0.3302 | 0.3193 | 0.2466 | 0.1431 | 0.3118 | 0.2650 |
| DecisionStump | 0.8466 | 0.6918 | 0.2974 | 0.1486 | 0.1239 | 0.1122 | **0.3386** | **0.3059** |
| MLP | 0.8325 | 0.6767 | 0.3469 | 0.1794 | 0.1507 | 0.1548 | 0.2237 | 0.1673 |
| ZeroR | 0.8397 | 0.5000 | 0.1603 | 0.0000 | 0.0000 | 0.1603 | 0.2583 | 0.2197 |

## Key Takeaways
1. **Leakage destroys validity:** Pre-split leakage inflates `RandomForest` MCC by **+0.5213** and `LazyIBK_KNN` MCC by **+0.4575**, while inverting the top-ranked model from `LogisticRegression` (sanitized) to `RandomForest`/`LazyIBK` (leaky).
2. **Accuracy is broken:** Sanitized `ZeroR` scores 83.97% Accuracy with 0.0000 MCC.
3. **Discriminative models fail effort-aware QA:** The best sanitized classifier (`LogisticRegression`, 0.7991 ROC-AUC) finds only **26.04%** of defects within 20% of LOC (`Popt20 = 0.2030`)—worse than `ZeroR` (0.2197)!
