# Final Zero-Leakage & Reproducibility Audit

## 1. Execution Manifest Integrity
- **Frozen Manifest:** [final_experiment_manifest.csv](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/results/v1_frozen/final_experiment_manifest.csv)
- **Total Executed Runs:** `4080` (`4080` OK, `0` failed/dropped).
- **Random Seeds:** 10 fixed seeds (`42..51`) across all 34 evaluation tasks (7 within-project NASA/PROMISE, 20 cross-release PROMISE-OOP, 7 LOPO cross-project) × 12 models.

## 2. Verified Leakage Prevention Controls (Code-Enforced)
1. **Shepperd et al. (2013) Data Sanitization (`src/data/datasets.py`):** Every dataset is deduplicated and stripped of identical-feature contradictory-label rows *prior* to splitting, eliminating the up to 42.53% exact duplicate leakage documented in Phase 2.
2. **Runtime Index Disjointness Assertion (`assert_disjoint_indices`):** Every CV fold asserts `set(train_idx) ∩ set(test_idx) == ∅`.
3. **In-Fold Preprocessing (`sklearn.pipeline.Pipeline`):** `SimpleImputer(median)`, `SignedLog1pTransformer`, and `StandardScaler` are fitted strictly on `X_train` inside every outer and inner fold.
4. **Strict Inner-OOF Meta-Stacking, Calibration, $\alpha^*$, and $\tau^*$ (`src/models/cedr.py`):** All CEDR hyperparameters (ensemble stacking weights, Platt vs. Isotonic calibrator selection, effort-elasticity exponent $\alpha^*$, and MCC threshold $\tau^*$) are learned exclusively via inner 5-fold stratified OOF predictions inside `X_train`.
5. **Automated Perturbation Zero-Leakage Unit Test (`tests/test_integrity.py`):** Verified via `pytest -v` (6/6 PASSED) that extreme perturbation of test rows cannot alter fitted parameters or predictions on other test rows (`atol=1e-12`), and identical seeds produce bit-for-bit identical predictions.
