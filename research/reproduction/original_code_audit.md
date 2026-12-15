# Forensic Paper-vs-Pipeline Audit of Bobade & Puri (2025)

**Foundational Paper:** V. Bobade and C. Puri, "Improving Software Defects Detection: An In-Depth Analysis of Machine Learning Methods and Static Analysis Tools for Greater Accuracy," *2025 International Conference on Machine Learning and Autonomous Systems (ICMLAS)*, Prawet, Thailand, Mar. 2025, pp. 502–507, DOI: `10.1109/ICMLAS64557.2025.10968410`.

## Scope & Transparency Note
The full text PDF of Bobade & Puri (2025) is subscription-gated on IEEE Xplore (`open_access.is_oa = false`, no open-access preprint, and no public GitHub repository). In strict adherence to scientific integrity, **no paywalled metrics are estimated or fabricated**. All verified specifications are drawn directly from the public IEEE Xplore record and OpenAlex metadata (`W4409796972`):
- **9 Named Weka-Family Classifiers:** SVM, Random Forest (RF), Logistic Regression, Naïve Bayes, Multilayer Perceptron (MLP), Decision Stump, J48, Lazy IBK, and ZeroR.
- **Benchmark Source:** PROMISE Software Engineering Repository (NASA MDP & static code metric datasets).
- **Methodological Focus:** Feature selection to improve **prediction accuracy** and lower computing cost.

We audited the canonical PROMISE datasets (`data/raw/nasa_promise/` and `data/raw/promise_oop/`) and faithfully implemented the exact 9-classifier Weka-equivalent pipeline under both an uncleaned/pre-split leaky regime and a Shepperd-cleaned/leakage-sanitized regime.

---

## Catalog of Verified Discrepancies & Validity Threats (`D1–D7`)

### D1 — Severe Duplicate-Row Leakage in Uncleaned PROMISE/NASA Benchmarks
- **Evidence:** [data_quality_audit.csv](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/research/reproduction/data_quality_audit.csv)
- **Quantification:** Exact duplicate feature-label rows account for **42.53%** of `kc1` (897/2,109), **28.16%** of `kc2` (147/522), **18.13%** of `jm1` (1,973/10,885), **13.98%** of `pc1` (155/1,109), and **19.65%** of `xerces-1.3`.
- **Impact:** Under standard random $k$-fold CV without deduplication, identical modules appear simultaneously in training and test folds, severely inflating instance-based (`Lazy IBK`) and high-variance tree (`RandomForest`, `J48`) models.

### D2 — Contradictory Ground-Truth Labels (Bayes-Impossible Noise)
- **Evidence:** [data_quality_audit.csv](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/research/reproduction/data_quality_audit.csv) (confirming Shepperd et al., *IEEE TSE* 2013).
- **Quantification:** Identical static-metric vectors carry *contradictory* defect labels (`0` and `1`) in **22.61%** of `kc2` (118/522), **12.00%** of `kc1` (253/2,109), **8.17%** of `jm1` (889/10,885), and **9.70%** of `poi-1.5`.
- **Impact:** Retaining contradictory rows corrupts both training loss and upper-bound achievable accuracy.

### D3 — Accuracy Paradox & Misleading `ZeroR` Baseline under Class Imbalance
- **Evidence:** [baseline_results.csv](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/research/reproduction/baseline_results.csv)
- **Quantification:** Defect rates in NASA/PROMISE range from **6.94%** (`pc1`) to **20.50%** (`kc2`), and down to **2.24%** in `jedit-4.3`. On sanitized NASA/PROMISE benchmarks, `ZeroR` achieves **83.97% Accuracy** (while detecting **0%** of defects: F1 = `0.0000`, MCC = `0.0000`), *outperforming* `J48` (83.09%), `MLP` (83.25%), and `NaiveBayes` (76.38%) on Accuracy!
- **Impact:** Optimizing or comparing SDP models by Accuracy obscures catastrophic minority-class failure.

### D4 — Pre-Split Preprocessing, Feature-Selection, and SMOTE Leakage
- **Evidence:** [baseline_results.csv](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/research/reproduction/baseline_results.csv)
- **Quantification:** Applying global scaling, mutual-information feature selection, and SMOTE prior to CV splits inflates `RandomForest` from **0.7901 $\to$ 0.9636 ROC-AUC** (+0.1735), **0.4720 $\to$ 0.9609 PR-AUC** (+0.4889), and **0.2949 $\to$ 0.8162 MCC** (+0.5213). Worse, it **inverts classifier rankings**: `RandomForest` and `LazyIBK_KNN` appear dominant under leakage, whereas under strict sanitization **`LogisticRegression` (0.7991 ROC-AUC, 0.3167 MCC) outperforms both `RandomForest` (0.7901, 0.2949) and `LazyIBK_KNN` (0.7289, 0.2658)**.

### D5 — Effort-Blind Probability Ranking Collapses QA Inspection Efficiency
- **Evidence:** [baseline_results.csv](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/research/reproduction/baseline_results.csv)
- **Quantification:** Under sanitized evaluation, the highest-AUC classifier (`LogisticRegression`, ROC-AUC = 0.7991) achieves only **0.2604 `Recall@20%LOC`** and **0.2030 `Popt20`**—*worse* than `ZeroR` (0.2197 `Popt20`) and a 1-level `DecisionStump` (0.3386 `Recall@20%LOC`, 0.3059 `Popt20`).
- **Root Cause:** Raw defect probability $\hat{p}(y=1 \mid x)$ correlates strongly with file size (`LOC`). Ranking by $\hat{p}$ concentrates QA effort on massive modules, exhausting the 20% LOC inspection budget while missing 70%–74% of defective modules.

### D6 — Non-Positive `LOC` Anomalies
- **Evidence:** [data_quality_audit.csv](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/research/reproduction/data_quality_audit.csv)
- **Quantification:** `pc4` (111 rows), `pc3` (52 rows), `pc1` (48 rows), and `camel-1.6` (20 rows) contain `LOC <= 0`, which breaks naive effort-density ratios (`p / LOC`) without explicit lower-bound sanitization.

### D7 — Severe Cross-Release Prior & Covariate Shift Ignored by Random CV
- **Evidence:** [data_quality_audit.csv](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/research/reproduction/data_quality_audit.csv)
- **Quantification:** Across chronological PROMISE-OOP releases, defect prevalence shifts wildly: `poi` (`59.5% → 11.8% → 64.4% → 63.6%`), `camel` (`3.8% → 35.5% → 16.6% → 19.5%`), `jedit` (`33.1% → 24.5% → 25.3% → 13.1% → 2.2%`), and `xalan` (`15.2% → 48.2% → 46.4% → 98.8%`). Random within-release CV fails to measure temporal generalization or threshold/calibration robustness.
