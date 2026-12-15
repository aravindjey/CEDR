# Phase 10: Independent Skeptical IEEE Peer-Review Audit

**Reviewer Persona:** Skeptical Associate Editor & Senior Reviewer for *IEEE Access* / *IEEE Transactions on Software Engineering*.
**Audited Artifact Set:** `results/v1_frozen/` (4,080 benchmark runs + 1,080 ablation runs + 216 sensitivity rows + 165 paired statistical tests), `research/reproduction/` (378 baseline reproduction runs + 34-dataset data-quality audit), `research/publication/final_figures/` (5 figures), `research/publication/final_tables/` (4 tables).

---

## 1. Novelty & Contribution Defensibility
- **Assessment:** **PASS (with mandatory Pareto framing).**
- **Audit Finding:** The paper must **not** claim universal dominance across every metric and regime. Specifically:
  1. In **within-project NASA/PROMISE** ($n=7$), `CEDR` is #1 on all 7 metrics simultaneously (`ROC-AUC = 0.8176`, `PR-AUC = 0.5046`, `MCC = 0.3696`, `Brier = 0.1015`, `ECE = 0.0459`, `Recall@20%LOC = 0.4663`, `Popt20 = 0.4278`), though its `Popt20` margin over fairly effort-adapted `ExactGBDT_Density` (`0.4255`) is small and non-significant ($p = 0.8125$).
  2. In **cross-release temporal shift** ($n=20$), `CEDR` is #1 among all supervised models (`Popt20 = 0.5052`, `ROC-AUC = 0.7049`, `MCC = 0.2395`, `Brier = 0.2232`), beating `HistGBDT_Density` (`0.4255`, Holm $p = 0.0057$) and all effort-blind baselines (Holm $p \le 7.63 \times 10^{-5}$), while pure unsupervised `Unsup_InvLOC` achieves a statistically indistinguishable `Popt20` (`0.5246`, $p = 0.3488$) with zero discriminative ability (`ROC-AUC = 0.5000`, `MCC = 0.0000`) and catastrophic failure on `jedit-4.2→4.3` (`0.01`).
  3. In **cross-project LOPO** ($n=7$), `ExactGBDT_Density` (`0.5497`) and `Unsup_InvLOC` (`0.5674`) slightly edge `CEDR` (`0.5380`, $p \ge 0.109$, n.s.).
  4. **Crucial Ablation Honesty:** In Phase 7, fixed physical defect density (`CEDR_FixedAlpha1.0`, $\alpha=1.0$) outperformed nested-tuned $\alpha^*$ (`0.4395` vs. `0.4310` within-project; `0.5165` vs. `0.5032` cross-release) due to small-release estimation variance. The manuscript **must** highlight this negative ablation finding explicitly and recommend $\alpha = 1.0$ as the default zero-variance inductive bias.

## 2. Data Leakage & Hidden Confounding Audit
- **Assessment:** **PASS (Zero Leakage Verified).**
- **Checks Verified:**
  - `src/data/datasets.py`: Shepperd deduplication & conflict removal executed before splitting; `assert_disjoint_indices` enforced on every CV fold.
  - `src/models/cedr.py`: All imputation, `SignedLog1p`, standardization, meta-stacking, calibration selection, $\alpha^*$, and $\tau^*$ learned strictly inside `X_train` via inner 5-fold OOF.
  - `tests/test_integrity.py`: 6/6 automated tests pass, including adversarial test-row perturbation invariance (`atol=1e-12`).
- **Subtle Methodological Artifact Flagged:** `ZeroR` outputs constant probability $p_i = c$; under ascending-LOC tie-breaking (`np.lexsort((e, -s))`), `ZeroR`'s `Popt20` degenerates identically to `Unsup_InvLOC`. This must be explicitly explained in the Experimental Setup / Results so readers are not confused by `ZeroR`'s high `Popt20`.

## 3. Baseline Fairness Audit
- **Assessment:** **PASS.**
- **Checks Verified:** Both `ExactGBDT_Density` and `HistGBDT_Density` receive the exact same `SignedLog1p` preprocessing and `LOC` effort normalization (`p/LOC`), and `Unsup_InvLOC` / `CBS_Plus` represent strong effort-aware literature baselines (Yang et al. 2016; Huang et al. 2018).
- **Compute Trade-off Disclosed:** `CEDR`'s 5-fold inner OOF stacking costs ~4.26 s/fold training time (vs. 0.59 s for `ExactGBDT_Density` and 0.54 s for `RandomForest`), while offering a 12× smaller serialized footprint than `RandomForest` (423.5 KB vs. 5,192.9 KB).

## 4. Statistical Validity & Multiple-Testing Rigor
- **Assessment:** **PASS.**
- All paired tests operate at the **independent task level** (averaging across 10 seeds first), preventing seed pseudoreplication.
- Honest small-$n$ caveat documented: for $n=7$ tasks (`within_project` and `cross_project_lopo`), the exact minimum two-sided Wilcoxon $p$-value is $0.015625$, so an 11-way Holm–Bonferroni correction yields a floor of $0.1719$. The manuscript must state this mathematical floor explicitly alongside BH-FDR $q$-values ($q = 0.0215$), unanimous 7/7 win counts, and Hedges' $g_z$ effect sizes.

## 5. Claims-vs-Evidence Traceability Matrix

| Manuscript Claim | Frozen Source File | Exact Verified Value |
|---|---|---|
| `kc1` has 42.53% exact duplicates; `kc2` has 22.61% conflicting labels | `research/reproduction/data_quality_audit.csv` | `42.53`, `22.61` |
| Pre-split leakage inflates RF MCC from 0.2949 to 0.8162 (+0.5213) | `research/reproduction/baseline_results.csv` | `0.2949` vs `0.8162` |
| Sanitized `ZeroR` gets 83.97% Acc with 0.0000 MCC | `research/reproduction/baseline_results.csv` | `0.8397`, `0.0000` |
| Within-project `CEDR` ranks #1 on all 7 metrics (`Popt20=0.4278`, `ROC-AUC=0.8176`, `MCC=0.3696`, `Brier=0.1015`) | `results/v1_frozen/final_experiment_manifest.csv` | Exact match |
| Cross-release `CEDR` beats RF/ExactGBDT 20/20 on `Popt20` (Holm $p=2.10\times 10^{-5}$) | `results/v1_frozen/statistical_tests.csv` | `20/0`, `2.10e-05` |
| Cross-release `CEDR` beats `HistGBDT_Density` 16/20 on `Popt20` (Holm $p=0.0057$) | `results/v1_frozen/statistical_tests.csv` | `16/4`, `0.0057` |
| `CEDR_FixedAlpha1.0` outperforms nested $\alpha^*$ (`0.4395` vs `0.4310` WP; `0.5165` vs `0.5032` CR) | `results/v1_frozen/ablations/ablation_results.csv` | Exact match |
| `CEDR` footprint is 423.5 KB vs 5,192.9 KB for `RandomForest` (12.3× smaller) | `results/v1_frozen/final_experiment_manifest.csv` | `423.48` vs `5192.88` |

## 6. Final Audit Verdict
**VERDICT: SCIENTIFICALLY DEFENSIBLE.** Zero data leakage, zero fabricated metrics, `4,080/4,080` benchmark runs and `1,080/1,080` ablation runs completed with zero failures, honest Pareto framing, and transparent negative-ablation reporting. Cleared to proceed to Phase 11 manuscript assembly.
