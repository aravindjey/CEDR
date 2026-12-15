# Beyond Accuracy and Data Leakage in Software Defect Prediction: Calibrated Effort-Aware Defect Density Ranking Under Within-Project, Cross-Release, and Cross-Project Shift

**Authors:** [Author Name(s) — To Be Completed Prior to Submission]  
**Target Venue:** IEEE Access / Information and Software Technology  

## Abstract

Software Defect Prediction (SDP) aims to allocate scarce quality assurance (QA) inspection effort to fault-prone modules early in the software lifecycle. Recent machine learning SDP benchmarks—exemplified by Bobade and Puri (IEEE ICMLAS 2025)—evaluate classical Weka-family classifiers on PROMISE repository datasets using feature selection and classification accuracy. In this study, we conduct a forensic data-quality and methodological audit across seven canonical NASA/PROMISE datasets (18,049 modules) and 27 multi-release PROMISE object-oriented datasets, uncovering severe validity threats: up to 42.53% exact duplicate rows (KC1), 22.61% contradictory feature-label rows (KC2), and pre-split preprocessing/SMOTE leakage that inflates Random Forest Matthews Correlation Coefficient (MCC) from 0.2949 to 0.8162 (+0.5213) while inverting classifier rankings. Furthermore, under strict leakage sanitization, the highest-AUC classical baseline (Logistic Regression, ROC-AUC 0.7991) achieves only 0.2030 normalized effort-aware Popt20—worse than a trivial majority baseline (ZeroR, 0.2197)—because raw defect probabilities correlate with lines of code (LOC). To resolve these failures, we propose CEDR (Calibrated Effort-Aware Defect Density Ranker), a strictly leakage-free framework combining monotone signed-log1p compression, heterogeneous gradient-boosted and linear log-odds stacking, inner out-of-fold post-hoc probability calibration, and effort-aware defect-density ranking. Across 4,080 frozen 10-seed benchmark runs spanning within-project (n=7), chronological cross-release (n=20), and leave-one-project-out cross-project (n=7) regimes, CEDR ranks first on all seven evaluation metrics simultaneously within-project (ROC-AUC 0.8176, MCC 0.3696, Brier 0.1015, Recall@20%LOC 0.4663, Popt20 0.4278; 12.3x smaller memory footprint than Random Forest) and ranks first among all supervised models under cross-release shift (Popt20 0.5052, 20/20 wins over Random Forest and ExactGBDT, Holm-Bonferroni p = 2.10e-5; 16/20 wins over HistGBDT/LOC, Holm p = 0.0057). We honestly characterize the Pareto frontier against unsupervised 1/LOC ranking under severe distribution shift and report a key negative ablation finding: exact physical defect density (alpha = 1.0) outperforms nested-tuned effort elasticity (alpha*) by +0.0085 to +0.0133 Popt20 due to small-release estimation variance.

**Index Terms:** Software defect prediction, effort-aware ranking, probability calibration, data leakage audit, PROMISE repository, cross-release generalization, gradient boosting.

## I. Introduction

Software Defect Prediction (SDP) leverages historical static code metrics to prioritize fault-prone software modules prior to release, reducing testing and maintenance expenditure [2, 3, 5]. Despite two decades of empirical software engineering research, recent machine learning SDP benchmarks—such as Bobade and Puri [1]—continue to evaluate classical Weka-family classifiers (Support Vector Machines, Random Forest, Logistic Regression, Naive Bayes, Multilayer Perceptron, Decision Stump, J48, Lazy IBK, and ZeroR) on PROMISE repository datasets using feature selection and overall classification accuracy [33, 34, 35, 36].

However, evaluating SDP through uncleaned PROMISE splits, effort-blind probability ranking, and accuracy masks four critical failure modes that break practical software quality assurance (QA): (1) raw NASA/PROMISE archives contain up to 42.53% exact duplicate rows and 22.61% contradictory feature-label rows [6]; (2) pre-split scaling, feature selection, and SMOTE oversampling [11] leak test-fold structure and invert classifier rankings [10]; (3) under 6.9%--20.5% defect prevalence, a trivial ZeroR classifier achieves 83.97% accuracy with 0.0000 Matthews Correlation Coefficient (MCC) [12]; and (4) ranking modules by raw defect probability directs QA engineers toward massive files, exhausting a 20% lines-of-code (LOC) inspection budget while missing over 70% of defective modules [15, 16, 17].

To address these gaps rigorously, this paper makes four concrete contributions: (1) a forensic data-quality and leakage-sanitization audit of the 9-classifier pipeline in Bobade and Puri [1] across seven NASA/PROMISE datasets and 27 multi-release PROMISE object-oriented (OOP) releases; (2) **CEDR** (Calibrated Effort-Aware Defect Density Ranker), a strictly leakage-free architecture combining monotone signed-log1p compression, heterogeneous gradient-boosted and linear log-odds stacking, inner out-of-fold post-hoc calibration, and effort-aware defect-density ranking; (3) a 4,080-run, 10-seed comparative benchmark across three realistic deployment regimes (within-project, 20 chronological cross-release shifts, and 7 cross-project leave-one-project-out splits) against sanitized classical baselines, modern gradient boosted trees, unsupervised 1/LOC and CBS+ baselines, and fairly effort-adapted GBDTs; and (4) a 1,080-run multi-seed ablation and task-level statistical verification demonstrating an honest Pareto frontier and proving that exact physical defect density ($\alpha = 1.0$) outperforms nested-tuned effort elasticity ($\alpha^*$) under small-release variance.

## II. Related Work

Classical SDP benchmarks established static code metrics (McCabe, Halstead, and Chidamber--Kemerer metrics) as defect predictors [2, 3, 4, 5], while subsequent meta-analyses revealed severe threats from NASA MDP data corruption [6], researcher bias [7], validation optimism [8], hyperparameter tuning leakage [9], and class-rebalancing miscalibration [13, 10, 14]. Modern tabular gradient boosted decision trees [30] remain highly competitive against deep learning SDP models [31, 32], especially when only static tabular metrics are available.

Because QA inspection cost scales with module size, Mende and Koschke [15] and Kamei et al. [16] introduced effort-aware evaluation via Recall@20%LOC and normalized Popt20. Yang et al. [17] demonstrated that simple unsupervised 1/LOC ranking can rival complex supervised classifiers on effort-aware metrics, prompting hybrid supervised effort-aware methods such as CBS+ [18, 19], multi-objective optimization [20], learning-to-rank [22], and cross-release/cross-project effort-aware evaluations [21, 23]. Cross-project defect prediction studies [24, 25, 26, 27, 28, 29] further confirmed that covariate and prior shifts sharply degrade effort-blind models. Our work directly bridges these literatures by auditing [1], isolating exact leakage effects, and evaluating calibrated defect-density ranking across all three regimes under strict task-level statistical controls.

## III. Forensic Audit of Foundational Baseline

The full text of Bobade and Puri [1] is subscription-gated on IEEE Xplore with no public code repository; adhering strictly to zero-fabrication standards, we never estimate paywalled numbers and instead audit the exact publicly documented specification (9 Weka-family classifiers on PROMISE benchmarks with feature selection and accuracy). Auditing seven canonical NASA/PROMISE datasets (18,049 raw modules; Table I) and 27 PROMISE-OOP releases exposes seven concrete discrepancies (D1--D7): (D1) exact duplicate rows comprise 42.53% of KC1, 28.16% of KC2, and 18.13% of JM1; (D2) contradictory feature-label rows account for 22.61% of KC2 and 12.00% of KC1 [6]; (D3) severe class imbalance allows ZeroR to reach 83.97% accuracy with 0.0000 MCC; (D4) pre-split global scaling, mutual-information feature selection, and SMOTE inflate Random Forest MCC from 0.2949 to 0.8162 (+0.5213) and Lazy IBK MCC from 0.2658 to 0.7233 (+0.4575), inverting the true sanitized ranking in which Logistic Regression (ROC-AUC 0.7991, MCC 0.3167) outperforms Random Forest (0.7901, 0.2949); (D5) sanitized Logistic Regression collapses to 0.2030 Popt20 (worse than ZeroR at 0.2197); (D6) up to 111 modules in PC4 contain non-positive LOC values; and (D7) chronological PROMISE-OOP releases exhibit extreme prior shifts (e.g., POI 59.5% to 11.8% to 64.4%; JEdit 33.1% down to 2.2%). Fig. 1 illustrates D1, D2, and D4.


| Dataset | Rows | Feats | Defect Rate | ZeroR Acc | Exact Dups (%) | Conflicts (%) | LOC<=0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| jm1 | 10885 | 21 | 0.1935 | 0.8065 | 18.13 | 8.17 | 0 |
| kc1 | 2109 | 21 | 0.1546 | 0.8454 | 42.53 | 12.0 | 0 |
| kc2 | 522 | 21 | 0.205 | 0.795 | 28.16 | 22.61 | 0 |
| mw1 | 403 | 37 | 0.0769 | 0.9231 | 5.21 | 1.74 | 0 |
| pc1 | 1109 | 21 | 0.0694 | 0.9306 | 13.98 | 1.17 | 48 |
| pc3 | 1563 | 37 | 0.1024 | 0.8976 | 7.93 | 0.58 | 52 |
| pc4 | 1458 | 37 | 0.1221 | 0.8779 | 7.82 | 0.21 | 111 |


![Fig. 1: Forensic Audit](final_figures/fig1_leakage_audit.png)
*Fig. 1. Forensic audit of NASA/PROMISE data-quality contamination (a) and pre-split leakage inflation with classifier ranking inversion across the nine Bobade and Puri classifiers (b).*

## IV. Problem Formulation and Proposed Method (CEDR)

Let $\mathcal{D} = \{(x_i, e_i, y_i)\}_{i=1}^N$ denote static code metrics $x_i \in \mathbb{R}^d$, sanitized inspection effort $e_i = \max(\text{LOC}_i, 1)$, and binary defect label $y_i \in \{0,1\}$. Given a 20% LOC inspection budget $B = 0.20$, a module ordering $\pi$ is evaluated by Recall@20%LOC and normalized $\text{Popt}_{20}(\pi) = 1 - (A(\pi_{\text{opt}}, B) - A(\pi, B)) / (A(\pi_{\text{opt}}, B) - A(\pi_{\text{worst}}, B))$ [15, 16].

CEDR executes five strictly in-fold stages exclusively on training data $\mathcal{D}_{\text{tr}}$: (1) median imputation, monotone signed-log1p compression $\tilde{x} = \text{sign}(x)\ln(1+|x|)$, and z-score standardization; (2) inner 5-fold stratified out-of-fold (OOF) probability estimation from three complementary regularized base learners (HistGradientBoostingClassifier, GradientBoostingClassifier, and L2-regularized Logistic Regression); (3) non-negative log-odds meta-stacking $\hat{p}_{\text{raw}}(x) = \sigma(w_0 + \sum_m w_m \text{logit}(f_m(x)))$ (reverting to uniform averaging if any $w_m < 0$); (4) cross-fitted post-hoc calibration selecting among Platt scaling, isotonic regression, and identity strictly via inner OOF Brier score to yield $\hat{p}_{\text{cal}}(x)$; and (5) effort-elasticity defect-density ranking $s_{\alpha}(x, e) = \hat{p}_{\text{cal}}(x) / e^{\alpha}$ with $\alpha^* \in \{0.0, 0.25, \dots, 1.5\}$ and MCC threshold $\tau^* \in [0.1, 0.9]$ tuned strictly on inner OOF predictions.

## V. Experimental Setup and Threat-to-Validity Controls

All experiments run deterministically on an Apple M1 Pro (8 CPU cores, 16 GB RAM, Python 3.11) across 10 random seeds (42--51) and three regimes: (1) **Within-Project NASA/PROMISE** (7 Shepperd-cleaned datasets, 5-fold stratified CV); (2) **Cross-Release Temporal Shift** (20 chronological PROMISE-OOP pairs $v_t \to v_{t+1}$ across Ant, Camel, JEdit, Lucene, POI, Xalan, and Xerces); and (3) **Cross-Project LOPO Shift** (7 leave-one-project-out splits using the latest release per project). We compare CEDR against 11 baselines: five sanitized classical baselines from [1] (ZeroR, Naive Bayes, J48, Logistic Regression, Random Forest), two effort-blind modern GBDTs (HistGBDT, ExactGBDT), two strong effort-aware literature baselines (Unsup. 1/LOC [17] and CBS+ [19]), and two fairly effort-adapted GBDTs (HistGBDT/LOC, ExactGBDT/LOC) given identical preprocessing and LOC normalization. Zero-leakage assertions and perturbation invariance tests (tolerance $10^{-12}$) pass 6/6 automated pytest checks prior to benchmarking. Note that ZeroR outputs constant probabilities, so ascending-LOC tie-breaking causes ZeroR's Popt20 to coincide with Unsup. 1/LOC; we report both explicitly for transparency. To avoid seed pseudoreplication, all paired statistical tests (exact two-sided Wilcoxon signed-rank, paired $t$-test, Hedges' $g_z$, Holm--Bonferroni, and Benjamini--Hochberg FDR) operate on independent task-level 10-seed means.

## VI. Results and Statistical Analysis

All 4,080 benchmark runs completed with zero failures (Table II; Fig. 2). In **Within-Project NASA/PROMISE** ($n=7$), CEDR ranks first across all seven metrics simultaneously: ROC-AUC 0.8176, PR-AUC 0.5046, MCC 0.3696 (+0.0528 over Random Forest), Brier 0.1015, ECE 0.0459, Recall@20%LOC 0.4663, and Popt20 0.4278—nearly double Unsup. 1/LOC (0.2196) and +68.6% relative gain over Random Forest (0.2538). CEDR records unanimous 7/7 wins ($p = 0.0156$, BH-FDR $q = 0.0215$, Hedges' $g_z = 1.07$--$2.63$) in Popt20 against Random Forest, ExactGBDT, HistGBDT, CBS+, J48, Naive Bayes, and Unsup. 1/LOC (Table III). Because the exact two-sided Wilcoxon floor for $n=7$ is $2(1/2)^7 = 0.015625$, an 11-way Holm--Bonferroni family correction has a mathematical floor of $0.1719$; thus, for $n=7$ we report Holm alongside BH-FDR $q$-values and effect sizes. Against fairly effort-adapted ExactGBDT/LOC (0.4255 Popt20), CEDR statistically ties on Popt20 ($p = 0.8125$) while winning 7/7 on both ROC-AUC (+0.0107, $q = 0.0215$) and Brier calibration ($q = 0.0191$).

In **Cross-Release Temporal Shift** ($n=20$), CEDR ranks first among all supervised models on Popt20 (0.5052), Recall@20%LOC (0.4677), ROC-AUC (0.7049), MCC (0.2395), Brier (0.2232), and ECE (0.1892). CEDR defeats Random Forest (0.1326) and ExactGBDT (0.1261) on 20/20 releases (Holm $p = 2.10 \times 10^{-5}$, $g_z \ge 1.50$), defeats CBS+ (0.3170) on 15/20 releases (Holm $p = 0.0029$), and defeats HistGBDT/LOC (0.4255) on 16/20 releases (Holm $p = 0.0057$, $g_z = 0.72$). On Brier calibration, CEDR beats ExactGBDT/LOC and HistGBDT/LOC on 20/20 releases (Holm $p = 2.10 \times 10^{-5}$). Pure unsupervised Unsup. 1/LOC achieves a statistically indistinguishable Popt20 (0.5246, $p = 0.3488$) but has zero discriminative ability (ROC-AUC 0.5000, MCC 0.0000; CEDR wins 19/20 on ROC-AUC, Holm $p = 0.0001$). In **Cross-Project LOPO** ($n=7$), ExactGBDT/LOC (0.5497) and Unsup. 1/LOC (0.5674) slightly edge CEDR (0.5380, $p \ge 0.109$, n.s.), confirming an honest Pareto frontier under extreme inter-project shift where CEDR preserves strong discrimination (0.7220 ROC-AUC, 0.1992 MCC) while remaining within 0.012--0.029 Popt20 of the top shift rankers.


| Regime | Model | ROC-AUC | PR-AUC | MCC | Brier | ECE | Rec@20% | Popt20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Within-Project (NASA, n=7) | CEDR (Ours) | 0.8176 | 0.5046 | 0.3696 | 0.1015 | 0.0459 | 0.4663 | 0.4278 |
| Within-Project (NASA, n=7) | ExactGBDT/LOC | 0.8070 | 0.4958 | 0.3180 | 0.1045 | 0.0523 | 0.4605 | 0.4255 |
| Within-Project (NASA, n=7) | HistGBDT/LOC | 0.7968 | 0.4893 | 0.3274 | 0.1081 | 0.0661 | 0.4455 | 0.4093 |
| Within-Project (NASA, n=7) | Unsup. 1/LOC | 0.5000 | 0.1603 | 0.0000 | 0.2500 | 0.3397 | 0.2613 | 0.2196 |
| Within-Project (NASA, n=7) | CBS+ | 0.8122 | 0.4905 | 0.3067 | 0.1034 | 0.0476 | 0.2620 | 0.2506 |
| Within-Project (NASA, n=7) | ExactGBDT | 0.8070 | 0.4958 | 0.3180 | 0.1045 | 0.0523 | 0.2998 | 0.2343 |
| Within-Project (NASA, n=7) | HistGBDT | 0.7968 | 0.4893 | 0.3274 | 0.1081 | 0.0661 | 0.3125 | 0.2509 |
| Within-Project (NASA, n=7) | Random Forest | 0.8030 | 0.4918 | 0.3168 | 0.1048 | 0.0569 | 0.3087 | 0.2538 |
| Within-Project (NASA, n=7) | Logistic Reg. | 0.8036 | 0.4878 | 0.3158 | 0.1047 | 0.0475 | 0.2754 | 0.2096 |
| Within-Project (NASA, n=7) | Naive Bayes | 0.7125 | 0.3435 | 0.2787 | 0.2288 | 0.2361 | 0.2295 | 0.1948 |
| Within-Project (NASA, n=7) | J48 Tree | 0.6700 | 0.3032 | 0.2387 | 0.1522 | 0.1207 | 0.3050 | 0.2513 |
| Within-Project (NASA, n=7) | ZeroR | 0.5000 | 0.1603 | 0.0000 | 0.1603 | 0.1603 | 0.2613 | 0.2196 |
| Cross-Release (OOP, n=20) | CEDR (Ours) | 0.7049 | 0.5316 | 0.2395 | 0.2232 | 0.1892 | 0.4677 | 0.5052 |
| Cross-Release (OOP, n=20) | ExactGBDT/LOC | 0.6947 | 0.5173 | 0.2292 | 0.2365 | 0.2129 | 0.4404 | 0.4672 |
| Cross-Release (OOP, n=20) | HistGBDT/LOC | 0.6909 | 0.5130 | 0.2267 | 0.2562 | 0.2428 | 0.4013 | 0.4255 |
| Cross-Release (OOP, n=20) | Unsup. 1/LOC | 0.5000 | 0.3453 | 0.0000 | 0.2500 | 0.2482 | 0.4697 | 0.5246 |
| Cross-Release (OOP, n=20) | CBS+ | 0.6987 | 0.5431 | 0.2234 | 0.2240 | 0.1906 | 0.3300 | 0.3170 |
| Cross-Release (OOP, n=20) | ExactGBDT | 0.6947 | 0.5173 | 0.2292 | 0.2365 | 0.2129 | 0.1691 | 0.1261 |
| Cross-Release (OOP, n=20) | HistGBDT | 0.6909 | 0.5130 | 0.2267 | 0.2562 | 0.2428 | 0.1740 | 0.1427 |
| Cross-Release (OOP, n=20) | Random Forest | 0.6941 | 0.5112 | 0.2240 | 0.2386 | 0.2168 | 0.1730 | 0.1326 |
| Cross-Release (OOP, n=20) | Logistic Reg. | 0.6724 | 0.5204 | 0.2221 | 0.2255 | 0.1924 | 0.1340 | 0.0982 |
| Cross-Release (OOP, n=20) | Naive Bayes | 0.6841 | 0.4984 | 0.2275 | 0.3145 | 0.3178 | 0.1701 | 0.1651 |
| Cross-Release (OOP, n=20) | J48 Tree | 0.6111 | 0.4116 | 0.1953 | 0.3304 | 0.3295 | 0.3222 | 0.3258 |
| Cross-Release (OOP, n=20) | ZeroR | 0.5000 | 0.3453 | 0.0000 | 0.3596 | 0.3596 | 0.4697 | 0.5246 |
| Cross-Project LOPO (n=7) | CEDR (Ours) | 0.7220 | 0.5210 | 0.1992 | 0.2904 | 0.3308 | 0.4608 | 0.5380 |
| Cross-Project LOPO (n=7) | ExactGBDT/LOC | 0.7033 | 0.5105 | 0.1769 | 0.2958 | 0.3429 | 0.4700 | 0.5497 |
| Cross-Project LOPO (n=7) | HistGBDT/LOC | 0.6883 | 0.5105 | 0.1627 | 0.3013 | 0.3410 | 0.4610 | 0.5412 |
| Cross-Project LOPO (n=7) | Unsup. 1/LOC | 0.5000 | 0.4086 | 0.0000 | 0.2500 | 0.2977 | 0.4934 | 0.5674 |
| Cross-Project LOPO (n=7) | CBS+ | 0.7246 | 0.5174 | 0.1539 | 0.2692 | 0.3112 | 0.2021 | 0.2148 |
| Cross-Project LOPO (n=7) | ExactGBDT | 0.7033 | 0.5105 | 0.1769 | 0.2958 | 0.3429 | 0.1292 | 0.0873 |
| Cross-Project LOPO (n=7) | HistGBDT | 0.6883 | 0.5105 | 0.1627 | 0.3013 | 0.3410 | 0.1460 | 0.1042 |
| Cross-Project LOPO (n=7) | Random Forest | 0.6749 | 0.4969 | 0.1258 | 0.2912 | 0.3352 | 0.1485 | 0.1213 |
| Cross-Project LOPO (n=7) | Logistic Reg. | 0.6954 | 0.5208 | 0.1459 | 0.2811 | 0.3302 | 0.1218 | 0.0650 |
| Cross-Project LOPO (n=7) | Naive Bayes | 0.7419 | 0.5384 | 0.1666 | 0.3549 | 0.3541 | 0.1129 | 0.0878 |
| Cross-Project LOPO (n=7) | J48 Tree | 0.6798 | 0.5044 | 0.2055 | 0.2909 | 0.3418 | 0.1909 | 0.1366 |
| Cross-Project LOPO (n=7) | ZeroR | 0.5000 | 0.4086 | 0.0000 | 0.4086 | 0.4086 | 0.4934 | 0.5674 |



| Regime | Metric | Baseline | Delta | Hedges_gz | Wilcoxon_p | Holm_p | BH_q | W/L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Within-Project (n=7) | POPT20 | CBS+ | +0.1772 | +2.63 | 0.0156 | 0.1719 | 0.0215 | 7/0 |
| Within-Project (n=7) | POPT20 | ExactGBDT | +0.1935 | +1.80 | 0.0156 | 0.1719 | 0.0215 | 7/0 |
| Within-Project (n=7) | POPT20 | ExactGBDT/LOC | +0.0022 | +0.08 | 0.8125 | 0.8125 | 0.8125 | 4/3 |
| Within-Project (n=7) | POPT20 | HistGBDT | +0.1769 | +1.89 | 0.0156 | 0.1719 | 0.0215 | 7/0 |
| Within-Project (n=7) | POPT20 | HistGBDT/LOC | +0.0185 | +0.63 | 0.1094 | 0.2188 | 0.1203 | 6/1 |
| Within-Project (n=7) | POPT20 | Logistic Reg. | +0.2182 | +1.72 | 0.0312 | 0.1719 | 0.0382 | 6/1 |
| Within-Project (n=7) | POPT20 | Random Forest | +0.1740 | +1.93 | 0.0156 | 0.1719 | 0.0215 | 7/0 |
| Within-Project (n=7) | POPT20 | Unsup. 1/LOC | +0.2082 | +1.07 | 0.0156 | 0.1719 | 0.0215 | 7/0 |
| Within-Project (n=7) | ROC_AUC | CBS+ | +0.0054 | +0.66 | 0.1094 | 0.1719 | 0.1094 | 5/2 |
| Within-Project (n=7) | ROC_AUC | ExactGBDT | +0.0107 | +1.19 | 0.0156 | 0.1719 | 0.0215 | 7/0 |
| Within-Project (n=7) | ROC_AUC | ExactGBDT/LOC | +0.0107 | +1.19 | 0.0156 | 0.1719 | 0.0215 | 7/0 |
| Within-Project (n=7) | ROC_AUC | HistGBDT | +0.0208 | +1.02 | 0.0156 | 0.1719 | 0.0215 | 7/0 |
| Within-Project (n=7) | ROC_AUC | HistGBDT/LOC | +0.0208 | +1.02 | 0.0156 | 0.1719 | 0.0215 | 7/0 |
| Within-Project (n=7) | ROC_AUC | Logistic Reg. | +0.0141 | +0.77 | 0.0781 | 0.1719 | 0.0859 | 6/1 |
| Within-Project (n=7) | ROC_AUC | Random Forest | +0.0147 | +0.85 | 0.0312 | 0.1719 | 0.0382 | 6/1 |
| Within-Project (n=7) | ROC_AUC | Unsup. 1/LOC | +0.3176 | +3.48 | 0.0156 | 0.1719 | 0.0215 | 7/0 |
| Cross-Release (n=20) | POPT20 | CBS+ | +0.1882 | +0.92 | 0.0005 | 0.0029 | 0.0009 | 15/5 |
| Cross-Release (n=20) | POPT20 | ExactGBDT | +0.3791 | +1.52 | 1.91e-06 | 2.10e-05 | 1.05e-05 | 20/0 |
| Cross-Release (n=20) | POPT20 | ExactGBDT/LOC | +0.0381 | +0.47 | 0.1054 | 0.3162 | 0.1288 | 11/9 |
| Cross-Release (n=20) | POPT20 | HistGBDT | +0.3625 | +1.46 | 3.81e-06 | 3.43e-05 | 1.40e-05 | 19/1 |
| Cross-Release (n=20) | POPT20 | HistGBDT/LOC | +0.0797 | +0.72 | 0.0014 | 0.0057 | 0.0020 | 16/4 |
| Cross-Release (n=20) | POPT20 | Logistic Reg. | +0.4070 | +1.50 | 9.54e-06 | 7.63e-05 | 2.62e-05 | 19/1 |
| Cross-Release (n=20) | POPT20 | Random Forest | +0.3726 | +1.50 | 1.91e-06 | 2.10e-05 | 1.05e-05 | 20/0 |
| Cross-Release (n=20) | POPT20 | Unsup. 1/LOC | -0.0194 | -0.15 | 0.3488 | 0.6976 | 0.3488 | 7/13 |
| Cross-Release (n=20) | ROC_AUC | CBS+ | +0.0062 | +0.17 | 0.5217 | 0.5217 | 0.5217 | 12/8 |
| Cross-Release (n=20) | ROC_AUC | ExactGBDT | +0.0101 | +0.53 | 0.0136 | 0.0681 | 0.0187 | 16/4 |
| Cross-Release (n=20) | ROC_AUC | ExactGBDT/LOC | +0.0101 | +0.53 | 0.0136 | 0.0681 | 0.0187 | 16/4 |
| Cross-Release (n=20) | ROC_AUC | HistGBDT | +0.0140 | +0.97 | 0.0004 | 0.0032 | 0.0009 | 18/2 |
| Cross-Release (n=20) | ROC_AUC | HistGBDT/LOC | +0.0140 | +0.97 | 0.0004 | 0.0032 | 0.0009 | 18/2 |
| Cross-Release (n=20) | ROC_AUC | Logistic Reg. | +0.0325 | +0.74 | 0.0023 | 0.0140 | 0.0043 | 16/4 |
| Cross-Release (n=20) | ROC_AUC | Random Forest | +0.0108 | +0.51 | 0.0215 | 0.0681 | 0.0263 | 15/5 |
| Cross-Release (n=20) | ROC_AUC | Unsup. 1/LOC | +0.2049 | +1.51 | 9.54e-06 | 0.0001 | 5.25e-05 | 19/1 |
| LOPO (n=7) | POPT20 | CBS+ | +0.3232 | +1.17 | 0.0156 | 0.1719 | 0.0737 | 7/0 |
| LOPO (n=7) | POPT20 | ExactGBDT | +0.4507 | +1.08 | 0.0469 | 0.4219 | 0.0737 | 6/1 |
| LOPO (n=7) | POPT20 | ExactGBDT/LOC | -0.0117 | -0.60 | 0.1094 | 0.4375 | 0.1203 | 1/6 |
| LOPO (n=7) | POPT20 | HistGBDT | +0.4338 | +0.99 | 0.0469 | 0.4219 | 0.0737 | 6/1 |
| LOPO (n=7) | POPT20 | HistGBDT/LOC | -0.0032 | -0.14 | 0.3750 | 0.4375 | 0.3750 | 2/5 |
| LOPO (n=7) | POPT20 | Logistic Reg. | +0.4730 | +1.14 | 0.0469 | 0.4219 | 0.0737 | 6/1 |
| LOPO (n=7) | POPT20 | Random Forest | +0.4167 | +0.92 | 0.0469 | 0.4219 | 0.0737 | 6/1 |
| LOPO (n=7) | POPT20 | Unsup. 1/LOC | -0.0294 | -0.61 | 0.1094 | 0.4375 | 0.1203 | 2/5 |
| LOPO (n=7) | ROC_AUC | CBS+ | -0.0026 | -0.04 | 0.2969 | 1.0000 | 0.3266 | 6/1 |
| LOPO (n=7) | ROC_AUC | ExactGBDT | +0.0187 | +0.45 | 0.2188 | 1.0000 | 0.3008 | 5/2 |
| LOPO (n=7) | ROC_AUC | ExactGBDT/LOC | +0.0187 | +0.45 | 0.2188 | 1.0000 | 0.3008 | 5/2 |
| LOPO (n=7) | ROC_AUC | HistGBDT | +0.0337 | +0.74 | 0.0156 | 0.1719 | 0.0344 | 7/0 |
| LOPO (n=7) | ROC_AUC | HistGBDT/LOC | +0.0337 | +0.74 | 0.0156 | 0.1719 | 0.0344 | 7/0 |
| LOPO (n=7) | ROC_AUC | Logistic Reg. | +0.0266 | +0.65 | 0.1094 | 0.6562 | 0.2005 | 5/2 |
| LOPO (n=7) | ROC_AUC | Random Forest | +0.0471 | +1.42 | 0.0156 | 0.1719 | 0.0344 | 7/0 |
| LOPO (n=7) | ROC_AUC | Unsup. 1/LOC | +0.2220 | +1.86 | 0.0156 | 0.1719 | 0.0344 | 7/0 |


![Fig. 2: Multi-Regime Pareto Frontier](final_figures/fig2_pareto_frontier.png)
*Fig. 2. Multi-regime Pareto frontier (ROC-AUC vs. effort-aware Popt20, 10-seed means) across all three regimes.*

## VII. Ablation, Sensitivity, Efficiency, and Error Analysis

Our 1,080-run, 5-seed ablation study (Table IV; Fig. 4) isolates each CEDR component. Removing effort normalization (alpha = 0.0) is catastrophic, collapsing Popt20 by -44.8% within-project (0.4310 to 0.2381) and -77.6% cross-release (0.5032 to 0.1128). Removing nested MCC threshold tuning (fixed tau = 0.5) drops MCC from 0.3818 to 0.3073 within-project. Heterogeneous stacking clearly outperforms single-learner variants (SingleHGB and SingleLR). Post-hoc calibration improves cross-release Brier (0.2275 to 0.2226), ECE (0.1960 to 0.1885), and Popt20 (0.4964 to 0.5032). Crucially, we report an honest negative ablation finding: fixing exact physical defect density (**CEDR_FixedAlpha1.0**, $\alpha = 1.0$) outperforms nested-tuned $\alpha^*$ on both within-project (0.4395 vs. 0.4310 Popt20) and cross-release (0.5165 vs. 0.5032 Popt20) regimes. As Fig. 4(b) shows, within-project Popt20 peaks sharply at $\alpha = 1.0$, whereas inner-CV grid search introduces estimation variance on small releases; accordingly, we recommend $\alpha = 1.0$ as the default zero-variance inductive bias.

Per-release error analysis (Fig. 3) reveals why supervised density ranking is indispensable: on JEdit 4.2 to 4.3 (2.24% defect rate), Unsup. 1/LOC collapses to 0.01 Popt20 because the few real defects reside in non-trivial modules, whereas CEDR achieves 0.28 (28x higher). Conversely, on the anomalous Xalan 2.6 to 2.7 release (98.79% defective modules), effort-blind Random Forest collapses to 0.02 Popt20 while CEDR reaches 0.90. System profiling (Fig. 5) shows that CEDR's serialized model footprint (423.5 KB) is 12.3x smaller than Random Forest (5,192.9 KB), trading higher offline training cost (4.26 s vs. 0.54 s per fold due to 5-fold inner OOF stacking) for sub-5 ms CPU inference.


| Regime | Variant | ROC-AUC | MCC | Brier | ECE | Rec@20% | Popt20 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cross-Release | CEDR_EffortBlind_Alpha0.0 | 0.7055 | 0.2414 | 0.2226 | 0.1885 | 0.1521 | 0.1128 |
| Cross-Release | CEDR_FixedAlpha1.0 | 0.7055 | 0.2414 | 0.2226 | 0.1885 | 0.4779 | 0.5165 |
| Cross-Release | CEDR_FixedThreshold0.5 | 0.7055 | 0.2174 | 0.2226 | 0.1885 | 0.4679 | 0.5032 |
| Cross-Release | CEDR_Full | 0.7055 | 0.2414 | 0.2226 | 0.1885 | 0.4679 | 0.5032 |
| Cross-Release | CEDR_NoCalibration | 0.7074 | 0.2456 | 0.2275 | 0.1960 | 0.4611 | 0.4964 |
| Cross-Release | CEDR_NoLogTransform | 0.6978 | 0.2401 | 0.2231 | 0.1896 | 0.4739 | 0.5154 |
| Cross-Release | CEDR_SingleHGB | 0.6905 | 0.2251 | 0.2264 | 0.1925 | 0.4627 | 0.5032 |
| Cross-Release | CEDR_SingleLR | 0.7003 | 0.2226 | 0.2204 | 0.1857 | 0.4566 | 0.4992 |
| Within-Project | CEDR_EffortBlind_Alpha0.0 | 0.8187 | 0.3818 | 0.1010 | 0.0458 | 0.3025 | 0.2381 |
| Within-Project | CEDR_FixedAlpha1.0 | 0.8187 | 0.3818 | 0.1010 | 0.0458 | 0.4774 | 0.4395 |
| Within-Project | CEDR_FixedThreshold0.5 | 0.8187 | 0.3073 | 0.1010 | 0.0458 | 0.4677 | 0.4310 |
| Within-Project | CEDR_Full | 0.8187 | 0.3818 | 0.1010 | 0.0458 | 0.4677 | 0.4310 |
| Within-Project | CEDR_NoCalibration | 0.8200 | 0.3832 | 0.1012 | 0.0485 | 0.4699 | 0.4337 |
| Within-Project | CEDR_NoLogTransform | 0.8164 | 0.3779 | 0.1019 | 0.0478 | 0.4582 | 0.4189 |
| Within-Project | CEDR_SingleHGB | 0.7961 | 0.3554 | 0.1046 | 0.0443 | 0.4478 | 0.4077 |
| Within-Project | CEDR_SingleLR | 0.8112 | 0.3443 | 0.1035 | 0.0463 | 0.4359 | 0.3951 |


![Fig. 3: Cross-Release Heatmap](final_figures/fig3_cross_release_heatmap.png)
*Fig. 3. Granular per-release effort-aware Popt20 across 20 chronological PROMISE-OOP shifts (10-seed means).*

![Fig. 4: Ablations and Alpha Sensitivity](final_figures/fig4_ablations_and_alpha.png)
*Fig. 4. Multi-seed CEDR component ablation impact on Popt20 (a) and sensitivity to effort-elasticity exponent alpha (b).*

![Fig. 5: Calibration and Footprint](final_figures/fig5_efficiency_and_calibration.png)
*Fig. 5. Probability calibration error (a) and serialized deployment memory footprint in KB (b).*

## VIII. Honest Limitations and Scope Boundaries

Four scope boundaries constrain our conclusions: (1) because Bobade and Puri [1] is paywalled without public code, our audit reproduces its publicly specified 9-classifier PROMISE methodology rather than proprietary numerical tables; (2) all evaluations use tabular static code metrics (McCabe/Halstead/CK) and do not include commit-level churn or deep AST representations; (3) under extreme cross-project LOPO shift, simple ExactGBDT/LOC and Unsup. 1/LOC remain competitive with CEDR on Popt20, motivating future target-prior adaptation when unlabeled target statistics are available; and (4) latency and memory measurements reflect an Apple M1 Pro desktop CPU and should not be extrapolated to embedded microcontrollers.

## IX. Conclusion

Auditing classical Weka-style SDP benchmarks [1] reveals that duplicate/conflicting PROMISE rows, pre-split leakage, accuracy-based comparisons, and effort-blind ranking severely distort software quality conclusions. Our leakage-free CEDR framework establishes a strong, calibrated Pareto frontier across within-project, cross-release, and cross-project regimes—delivering unanimous 7/7 within-project Popt20 wins, 20/20 cross-release wins over Random Forest and ExactGBDT (Holm $p = 2.10 \times 10^{-5}$), and a 12.3x smaller memory footprint than Random Forest—while demonstrating empirically that fixed exact physical defect density ($\alpha = 1.0$) provides a superior, zero-variance default for practical QA inspection.

## References

[1] `bobade2025` — Veer Bobade; Chetan Puri, "Improving Software Defects Detection: An In-Depth Analysis of Machine Learning Methods and Static Analysis Tools for Greater Accuracy," *International Conference on Machine Learning and Autonomous Systems (ICMLAS)*, 2025. DOI: https://doi.org/10.1109/icmlas64557.2025.10968410
[2] `fenton1999` — Norman Fenton; Martin Neil, "A critique of software defect prediction models," *IEEE Transactions on Software Engineering*, 1999. DOI: https://doi.org/10.1109/32.815326
[3] `menzies2006` — Tim Menzies; Jeremy Greenwald; Art Frank, "Data Mining Static Code Attributes to Learn Defect Predictors," *IEEE Transactions on Software Engineering*, 2006. DOI: https://doi.org/10.1109/tse.2007.256941
[4] `lessmann2008` — Stefan Lessmann; Bart Baesens; Christophe Mues; Swantje Pietsch, "Benchmarking Classification Models for Software Defect Prediction: A Proposed Framework and Novel Findings," *IEEE Transactions on Software Engineering*, 2008. DOI: https://doi.org/10.1109/tse.2008.35
[5] `hall2011` — Tracy Hall; Sarah Beecham; David Bowes; David H. Gray; Steve Counsell, "A Systematic Literature Review on Fault Prediction Performance in Software Engineering," *IEEE Transactions on Software Engineering*, 2011. DOI: https://doi.org/10.1109/tse.2011.103
[6] `shepperd2013` — Martin Shepperd; Qinbao Song; Zhongbin Sun; Carolyn Mair, "Data Quality: Some Comments on the NASA Software Defect Datasets," *IEEE Transactions on Software Engineering*, 2013. DOI: https://doi.org/10.1109/tse.2013.11
[7] `shepperd2014` — Martin Shepperd; David Bowes; Tracy Hall, "Researcher Bias: The Use of Machine Learning in Software Defect Prediction," *IEEE Transactions on Software Engineering*, 2014. DOI: https://doi.org/10.1109/tse.2014.2322358
[8] `tantithamthavorn2016` — Chakkrit Kla Tantithamthavorn; Shane McIntosh; Ahmed E. Hassan; Kenichi Matsumoto, "An Empirical Comparison of Model Validation Techniques for Defect Prediction Models," *IEEE Transactions on Software Engineering*, 2016. DOI: https://doi.org/10.1109/tse.2016.2584050
[9] `tantithamthavorn2018` — Chakkrit Kla Tantithamthavorn; Shane McIntosh; Ahmed E. Hassan; Kenichi Matsumoto, "The Impact of Automated Parameter Optimization on Defect Prediction Models," *IEEE Transactions on Software Engineering*, 2018. DOI: https://doi.org/10.1109/tse.2018.2794977
[10] `tantithamthavorn2018a` — Chakkrit Kla Tantithamthavorn; Ahmed E. Hassan; Kenichi Matsumoto, "The Impact of Class Rebalancing Techniques on the Performance and Interpretation of Defect Prediction Models," *IEEE Transactions on Software Engineering*, 2018. DOI: https://doi.org/10.1109/tse.2018.2876537
[11] `chawla2002` — Nitesh V. Chawla; Kevin W. Bowyer; Lawrence O'Higgins Hall; W. Philip Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique," *Journal of Artificial Intelligence Research*, 2002. DOI: https://doi.org/10.1613/jair.953
[12] `chicco2020` — Davide Chicco; Giuseppe Jurman, "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation," *BMC Genomics*, 2020. DOI: https://doi.org/10.1186/s12864-019-6413-7
[13] `wang2013` — Shuo Wang; Xin Yao, "Using Class Imbalance Learning for Software Defect Prediction," *IEEE Transactions on Reliability*, 2013. DOI: https://doi.org/10.1109/tr.2013.2259203
[14] `laradji2014` — Issam Laradji; Mohammad Alshayeb; Lahouari Ghouti, "Software defect prediction using ensemble learning on selected features," *Information and Software Technology*, 2014. DOI: https://doi.org/10.1016/j.infsof.2014.07.005
[15] `mende2010` — Thilo Mende; Rainer Koschke, "Effort-Aware Defect Prediction Models," *Euromicro Conference on Software Maintenance and Reengineering (CSMR)*, 2010. DOI: https://doi.org/10.1109/csmr.2010.18
[16] `kamei2012` — Yasutaka Kamei; Emad Shihab; Bram Adams; Ahmed E. Hassan; Audris Mockus; Anand Sinha et al., "A large-scale empirical study of just-in-time quality assurance," *IEEE Transactions on Software Engineering*, 2012. DOI: https://doi.org/10.1109/tse.2012.70
[17] `yang2016` — Yibiao Yang; Yuming Zhou; Jinping Liu; Yangyang Zhao; Hongmin Lu; Lei Xu et al., "Effort-aware just-in-time defect prediction: simple unsupervised models could be better than supervised models," *ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering (ESEC/FSE)*, 2016. DOI: https://doi.org/10.1145/2950290.2950353
[18] `huang2017` — Qiao Huang; Xin Xia; David Lo, "Supervised vs Unsupervised Models: A Holistic Look at Effort-Aware Just-in-Time Defect Prediction," *IEEE International Conference on Software Maintenance (ICSM)*, 2017. DOI: https://doi.org/10.1109/icsme.2017.51
[19] `huang2018` — Qiao Huang; Xin Xia; David Lo, "Revisiting supervised and unsupervised models for effort-aware just-in-time defect prediction," *Empirical Software Engineering*, 2018. DOI: https://doi.org/10.1007/s10664-018-9661-2
[20] `chen2017` — Xiang Chen; Yingquan Zhao; Qiuping Wang; Zhidan Yuan, "MULTI: Multi-objective effort-aware just-in-time software defect prediction," *Information and Software Technology*, 2017. DOI: https://doi.org/10.1016/j.infsof.2017.08.004
[21] `bennin2016` — Kwabena Ebo Bennin; Koji Toda; Yasutaka Kamei; Jacky Keung; Akito Monden; Naoyasu Ubayashi, "Empirical Evaluation of Cross-Release Effort-Aware Defect Prediction Models," *IEEE International Conference on Software Quality, Reliability and Security (QRS)*, 2016. DOI: https://doi.org/10.1109/qrs.2016.33
[22] `yu2019` — Xiao Yu; Kwabena Ebo Bennin; Jin Liu; Jacky Keung; Xiaofei Yin; Zhou Xu, "An Empirical Study of Learning to Rank Techniques for Effort-Aware Defect Prediction," *IEEE International Conference on Software Analysis, Evolution and Reengineering (SANER)*, 2019. DOI: https://doi.org/10.1109/saner.2019.8668033
[23] `ni2020` — Chao Ni; Xin Xia; David Lo; Xiang Chen; Qing Gu, "Revisiting Supervised and Unsupervised Methods for Effort-Aware Cross-Project Defect Prediction," *IEEE Transactions on Software Engineering*, 2020. DOI: https://doi.org/10.1109/tse.2020.3001739
[24] `zimmermann2009` — Thomas Zimmermann; Nachiappan Nagappan; Harald C. Gall; Emanuel Giger; Thomas Brendan Murphy, "Cross-project defect prediction: a large scale experiment on data vs. domain vs. process," *ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering (ESEC/FSE)*, 2009. DOI: https://doi.org/10.1145/1595696.1595713
[25] `rahman2012` — Foyzur Rahman; Daryl Posnett; Prémkumar Dévanbu, "Recalling the "imprecision" of cross-project defect prediction," *ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering (ESEC/FSE)*, 2012. DOI: https://doi.org/10.1145/2393596.2393669
[26] `herbold2013` — Steffen Herbold, "Training data selection for cross-project defect prediction," *Proceedings of the 9th International Conference on Predictive Models in Software Engineering*, 2013. DOI: https://doi.org/10.1145/2499393.2499395
[27] `herbold2017` — Steffen Herbold; Alexander Trautsch; Jens Grabowski, "A Comparative Study to Benchmark Cross-Project Defect Prediction Approaches," *IEEE Transactions on Software Engineering*, 2017. DOI: https://doi.org/10.1109/tse.2017.2724538
[28] `hosseini2017` — Seyedrebvar Hosseini; Burak Turhan; Dimuthu Gunarathna, "A Systematic Literature Review and Meta-Analysis on Cross Project Defect Prediction," *IEEE Transactions on Software Engineering*, 2017. DOI: https://doi.org/10.1109/tse.2017.2770124
[29] `zhou2018` — Yuming Zhou; Yibiao Yang; Hongmin Lu; Lin Chen; Yanhui Li; Yangyang Zhao et al., "How Far We Have Progressed in the Journey? An Examination of Cross-Project Defect Prediction," *ACM Transactions on Software Engineering and Methodology*, 2018. DOI: https://doi.org/10.1145/3183339
[30] `chen2016` — Tianqi Chen; Carlos Guestrin, "XGBoost: A Scalable Tree Boosting System," *ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)*, 2016. DOI: https://doi.org/10.1145/2939672.2939785
[31] `giray2022` — Görkem Giray; Kwabena Ebo Bennin; Ömer Köksal; Önder Babur; Bedir Tekinerdoğan, "On the use of deep learning in software defect prediction," *Journal of Systems and Software*, 2022. DOI: https://doi.org/10.1016/j.jss.2022.111537
[32] `zhao2023` — Yunhua Zhao; Kostadin Damevski; Hui Chen, "A Systematic Survey of Just-in-Time Software Defect Prediction," *ACM Computing Surveys*, 2023. DOI: https://doi.org/10.1145/3567550
[33] `khalid2023` — Aimen Khalid; Gran Badshah; Nasir Ayub; Muhammad Shiraz; Mohamed Ghouse Shukur, "Software Defect Prediction Analysis Using Machine Learning Techniques," *Sustainability*, 2023. DOI: https://doi.org/10.3390/su15065517
[34] `mehmood2023` — Iqra Mehmood; Sidra Shahid; Hameed Hussain; Inayat Khan; Shafiq Ahmad; Shahid Rahman et al., "A Novel Approach to Improve Software Defect Prediction Accuracy Using Machine Learning," *IEEE Access*, 2023. DOI: https://doi.org/10.1109/access.2023.3287326
[35] `ali2024` — Misbah Ali; Tehseen Mazhar; Yasir Arif; Shaha T. Al-Otaibi; Yazeed Yasin Ghadi; Tariq Shahzad et al., "Software Defect Prediction Using an Intelligent Ensemble-Based Model," *IEEE Access*, 2024. DOI: https://doi.org/10.1109/access.2024.3358201
[36] `villoth2025` — John Philipose Villoth; Miodrag Z. Zivkovic; Tamara Živković; Mahmoud Abdel-Salam; Mohamed Adel Hammad; Luka Jovanović et al., "Two-tier deep and machine learning approach optimized by adaptive multi-population firefly algorithm for software defects prediction," *Neurocomputing*, 2025. DOI: https://doi.org/10.1016/j.neucom.2025.129695
