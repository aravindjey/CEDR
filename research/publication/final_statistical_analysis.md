# Final Paired Statistical Analysis Report

## Design & Anti-Pseudoreplication Control
- All paired tests are performed at the **independent task level** (averaging across the 10 random seeds within each task before testing) so repeated random seeds on the same dataset never inflate effective sample size $n$.
- Task counts: `within_project` ($n = 7$ NASA/PROMISE datasets), `cross_release` ($n = 20$ chronological PROMISE-OOP release pairs), `cross_project_lopo` ($n = 7$ Leave-One-Project-Out target projects).
- Tests reported: two-sided paired $t$-test, exact two-sided Wilcoxon signed-rank test, Shapiro–Wilk normality test on paired differences, small-sample bias-corrected **Hedges' $g_z$**, family-wise **Holm–Bonferroni** $p$-values, and **Benjamini–Hochberg FDR** $q$-values (both family-wise and global).
- Full table saved to [statistical_tests.csv](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/results/v1_frozen/statistical_tests.csv).

## Regime: `within_project` — Primary Effort-Aware Metric (`popt20`)
| baseline | cedr_mean | baseline_mean | delta_favors_cedr | hedges_gz | wilcoxon_p | holm_family_w_p | bh_fdr_w_q | wins | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CBS_Plus | 0.4278 | 0.2506 | 0.1772 | 2.6320 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| ExactGBDT | 0.4278 | 0.2343 | 0.1935 | 1.7970 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| ExactGBDT_Density | 0.4278 | 0.4255 | 0.0022 | 0.0780 | 0.8125 | 0.8125 | 0.8125 | 4 | 3 |
| HistGBDT | 0.4278 | 0.2509 | 0.1769 | 1.8860 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| HistGBDT_Density | 0.4278 | 0.4093 | 0.0185 | 0.6300 | 0.1094 | 0.2188 | 0.1203 | 6 | 1 |
| J48_DecisionTree | 0.4278 | 0.2513 | 0.1765 | 2.1000 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| LogisticRegression | 0.4278 | 0.2096 | 0.2182 | 1.7220 | 0.0312 | 0.1719 | 0.0382 | 6 | 1 |
| NaiveBayes | 0.4278 | 0.1948 | 0.2330 | 1.5520 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| RandomForest | 0.4278 | 0.2538 | 0.1740 | 1.9250 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| Unsup_InvLOC | 0.4278 | 0.2196 | 0.2082 | 1.0660 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| ZeroR | 0.4278 | 0.2196 | 0.2082 | 1.0660 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |

## Regime: `within_project` — Discrimination (`roc_auc`) & Calibration (`brier`)
| metric | baseline | cedr_mean | baseline_mean | delta_favors_cedr | hedges_gz | wilcoxon_p | holm_family_w_p | bh_fdr_w_q | wins | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| roc_auc | CBS_Plus | 0.8176 | 0.8122 | 0.0054 | 0.6610 | 0.1094 | 0.1719 | 0.1094 | 5 | 2 |
| roc_auc | ExactGBDT | 0.8176 | 0.8070 | 0.0107 | 1.1930 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| roc_auc | ExactGBDT_Density | 0.8176 | 0.8070 | 0.0107 | 1.1930 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| roc_auc | HistGBDT | 0.8176 | 0.7968 | 0.0208 | 1.0250 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| roc_auc | HistGBDT_Density | 0.8176 | 0.7968 | 0.0208 | 1.0250 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| roc_auc | J48_DecisionTree | 0.8176 | 0.6700 | 0.1477 | 2.0180 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| roc_auc | LogisticRegression | 0.8176 | 0.8036 | 0.0141 | 0.7710 | 0.0781 | 0.1719 | 0.0859 | 6 | 1 |
| roc_auc | NaiveBayes | 0.8176 | 0.7125 | 0.1051 | 1.5590 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| roc_auc | RandomForest | 0.8176 | 0.8030 | 0.0147 | 0.8500 | 0.0312 | 0.1719 | 0.0382 | 6 | 1 |
| roc_auc | Unsup_InvLOC | 0.8176 | 0.5000 | 0.3176 | 3.4800 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| roc_auc | ZeroR | 0.8176 | 0.5000 | 0.3176 | 3.4800 | 0.0156 | 0.1719 | 0.0215 | 7 | 0 |
| brier | CBS_Plus | 0.1015 | 0.1034 | 0.0019 | 0.9060 | 0.0312 | 0.1719 | 0.0344 | 6 | 1 |
| brier | ExactGBDT | 0.1015 | 0.1045 | 0.0030 | 0.9580 | 0.0156 | 0.1719 | 0.0191 | 7 | 0 |
| brier | ExactGBDT_Density | 0.1015 | 0.1045 | 0.0030 | 0.9580 | 0.0156 | 0.1719 | 0.0191 | 7 | 0 |
| brier | HistGBDT | 0.1015 | 0.1081 | 0.0066 | 0.8660 | 0.0156 | 0.1719 | 0.0191 | 7 | 0 |
| brier | HistGBDT_Density | 0.1015 | 0.1081 | 0.0066 | 0.8660 | 0.0156 | 0.1719 | 0.0191 | 7 | 0 |
| brier | J48_DecisionTree | 0.1015 | 0.1522 | 0.0507 | 1.1220 | 0.0156 | 0.1719 | 0.0191 | 7 | 0 |
| brier | LogisticRegression | 0.1015 | 0.1047 | 0.0031 | 1.0280 | 0.0156 | 0.1719 | 0.0191 | 7 | 0 |
| brier | NaiveBayes | 0.1015 | 0.2288 | 0.1272 | 0.8660 | 0.0156 | 0.1719 | 0.0191 | 7 | 0 |
| brier | RandomForest | 0.1015 | 0.1048 | 0.0032 | 1.0390 | 0.0781 | 0.1719 | 0.0781 | 5 | 2 |
| brier | Unsup_InvLOC | 0.1015 | 0.2500 | 0.1485 | 2.6500 | 0.0156 | 0.1719 | 0.0191 | 7 | 0 |
| brier | ZeroR | 0.1015 | 0.1603 | 0.0588 | 1.1940 | 0.0156 | 0.1719 | 0.0191 | 7 | 0 |

## Regime: `cross_release` — Primary Effort-Aware Metric (`popt20`)
| baseline | cedr_mean | baseline_mean | delta_favors_cedr | hedges_gz | wilcoxon_p | holm_family_w_p | bh_fdr_w_q | wins | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CBS_Plus | 0.5052 | 0.3170 | 0.1882 | 0.9170 | 0.0005 | 0.0029 | 0.0009 | 15 | 5 |
| ExactGBDT | 0.5052 | 0.1261 | 0.3791 | 1.5250 | 1.91e-06 | 2.10e-05 | 1.05e-05 | 20 | 0 |
| ExactGBDT_Density | 0.5052 | 0.4672 | 0.0381 | 0.4690 | 0.1054 | 0.3162 | 0.1288 | 11 | 9 |
| HistGBDT | 0.5052 | 0.1427 | 0.3625 | 1.4570 | 3.81e-06 | 3.43e-05 | 1.40e-05 | 19 | 1 |
| HistGBDT_Density | 0.5052 | 0.4255 | 0.0797 | 0.7210 | 0.0014 | 0.0057 | 0.0020 | 16 | 4 |
| J48_DecisionTree | 0.5052 | 0.3258 | 0.1794 | 0.9060 | 0.0009 | 0.0043 | 0.0013 | 15 | 5 |
| LogisticRegression | 0.5052 | 0.0982 | 0.4070 | 1.5040 | 9.54e-06 | 7.63e-05 | 2.62e-05 | 19 | 1 |
| NaiveBayes | 0.5052 | 0.1651 | 0.3401 | 1.3640 | 1.91e-05 | 0.0001 | 4.20e-05 | 18 | 2 |
| RandomForest | 0.5052 | 0.1326 | 0.3726 | 1.4960 | 1.91e-06 | 2.10e-05 | 1.05e-05 | 20 | 0 |
| Unsup_InvLOC | 0.5052 | 0.5246 | -0.0194 | -0.1520 | 0.3488 | 0.6976 | 0.3488 | 7 | 13 |
| ZeroR | 0.5052 | 0.5246 | -0.0194 | -0.1520 | 0.3488 | 0.6976 | 0.3488 | 7 | 13 |

## Regime: `cross_release` — Discrimination (`roc_auc`) & Calibration (`brier`)
| metric | baseline | cedr_mean | baseline_mean | delta_favors_cedr | hedges_gz | wilcoxon_p | holm_family_w_p | bh_fdr_w_q | wins | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| roc_auc | CBS_Plus | 0.7049 | 0.6987 | 0.0062 | 0.1720 | 0.5217 | 0.5217 | 0.5217 | 12 | 8 |
| roc_auc | ExactGBDT | 0.7049 | 0.6947 | 0.0101 | 0.5290 | 0.0136 | 0.0681 | 0.0187 | 16 | 4 |
| roc_auc | ExactGBDT_Density | 0.7049 | 0.6947 | 0.0101 | 0.5290 | 0.0136 | 0.0681 | 0.0187 | 16 | 4 |
| roc_auc | HistGBDT | 0.7049 | 0.6909 | 0.0140 | 0.9670 | 0.0004 | 0.0032 | 0.0009 | 18 | 2 |
| roc_auc | HistGBDT_Density | 0.7049 | 0.6909 | 0.0140 | 0.9670 | 0.0004 | 0.0032 | 0.0009 | 18 | 2 |
| roc_auc | J48_DecisionTree | 0.7049 | 0.6111 | 0.0938 | 1.1590 | 0.0001 | 0.0012 | 0.0005 | 19 | 1 |
| roc_auc | LogisticRegression | 0.7049 | 0.6724 | 0.0325 | 0.7360 | 0.0023 | 0.0140 | 0.0043 | 16 | 4 |
| roc_auc | NaiveBayes | 0.7049 | 0.6841 | 0.0207 | 0.3150 | 0.1140 | 0.2280 | 0.1254 | 15 | 5 |
| roc_auc | RandomForest | 0.7049 | 0.6941 | 0.0108 | 0.5110 | 0.0215 | 0.0681 | 0.0263 | 15 | 5 |
| roc_auc | Unsup_InvLOC | 0.7049 | 0.5000 | 0.2049 | 1.5110 | 9.54e-06 | 0.0001 | 5.25e-05 | 19 | 1 |
| roc_auc | ZeroR | 0.7049 | 0.5000 | 0.2049 | 1.5110 | 9.54e-06 | 0.0001 | 5.25e-05 | 19 | 1 |
| brier | CBS_Plus | 0.2232 | 0.2240 | 0.0008 | 0.0610 | 0.5706 | 0.7768 | 0.5706 | 11 | 9 |
| brier | ExactGBDT | 0.2232 | 0.2365 | 0.0133 | 1.3000 | 1.91e-06 | 2.10e-05 | 4.20e-06 | 20 | 0 |
| brier | ExactGBDT_Density | 0.2232 | 0.2365 | 0.0133 | 1.3000 | 1.91e-06 | 2.10e-05 | 4.20e-06 | 20 | 0 |
| brier | HistGBDT | 0.2232 | 0.2562 | 0.0330 | 1.8460 | 1.91e-06 | 2.10e-05 | 4.20e-06 | 20 | 0 |
| brier | HistGBDT_Density | 0.2232 | 0.2562 | 0.0330 | 1.8460 | 1.91e-06 | 2.10e-05 | 4.20e-06 | 20 | 0 |
| brier | J48_DecisionTree | 0.2232 | 0.3304 | 0.1072 | 2.2190 | 1.91e-06 | 2.10e-05 | 4.20e-06 | 20 | 0 |
| brier | LogisticRegression | 0.2232 | 0.2255 | 0.0022 | 0.1450 | 0.3884 | 0.7768 | 0.4272 | 14 | 6 |
| brier | NaiveBayes | 0.2232 | 0.3145 | 0.0913 | 0.7440 | 0.0005 | 0.0024 | 0.0008 | 19 | 1 |
| brier | RandomForest | 0.2232 | 0.2386 | 0.0154 | 0.7660 | 0.0006 | 0.0024 | 0.0008 | 18 | 2 |
| brier | Unsup_InvLOC | 0.2232 | 0.2500 | 0.0268 | 0.2180 | 0.2305 | 0.6915 | 0.2817 | 14 | 6 |
| brier | ZeroR | 0.2232 | 0.3596 | 0.1364 | 0.8130 | 3.62e-05 | 0.0002 | 6.64e-05 | 18 | 2 |

## Regime: `cross_project_lopo` — Primary Effort-Aware Metric (`popt20`)
| baseline | cedr_mean | baseline_mean | delta_favors_cedr | hedges_gz | wilcoxon_p | holm_family_w_p | bh_fdr_w_q | wins | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CBS_Plus | 0.5380 | 0.2148 | 0.3232 | 1.1730 | 0.0156 | 0.1719 | 0.0737 | 7 | 0 |
| ExactGBDT | 0.5380 | 0.0873 | 0.4507 | 1.0760 | 0.0469 | 0.4219 | 0.0737 | 6 | 1 |
| ExactGBDT_Density | 0.5380 | 0.5497 | -0.0117 | -0.5970 | 0.1094 | 0.4375 | 0.1203 | 1 | 6 |
| HistGBDT | 0.5380 | 0.1042 | 0.4338 | 0.9940 | 0.0469 | 0.4219 | 0.0737 | 6 | 1 |
| HistGBDT_Density | 0.5380 | 0.5412 | -0.0032 | -0.1410 | 0.3750 | 0.4375 | 0.3750 | 2 | 5 |
| J48_DecisionTree | 0.5380 | 0.1366 | 0.4013 | 1.0960 | 0.0469 | 0.4219 | 0.0737 | 6 | 1 |
| LogisticRegression | 0.5380 | 0.0650 | 0.4730 | 1.1390 | 0.0469 | 0.4219 | 0.0737 | 6 | 1 |
| NaiveBayes | 0.5380 | 0.0878 | 0.4501 | 1.1220 | 0.0312 | 0.3125 | 0.0737 | 6 | 1 |
| RandomForest | 0.5380 | 0.1213 | 0.4167 | 0.9240 | 0.0469 | 0.4219 | 0.0737 | 6 | 1 |
| Unsup_InvLOC | 0.5380 | 0.5674 | -0.0294 | -0.6130 | 0.1094 | 0.4375 | 0.1203 | 2 | 5 |
| ZeroR | 0.5380 | 0.5674 | -0.0294 | -0.6130 | 0.1094 | 0.4375 | 0.1203 | 2 | 5 |

## Regime: `cross_project_lopo` — Discrimination (`roc_auc`) & Calibration (`brier`)
| metric | baseline | cedr_mean | baseline_mean | delta_favors_cedr | hedges_gz | wilcoxon_p | holm_family_w_p | bh_fdr_w_q | wins | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| roc_auc | CBS_Plus | 0.7220 | 0.7246 | -0.0026 | -0.0440 | 0.2969 | 1.0000 | 0.3266 | 6 | 1 |
| roc_auc | ExactGBDT | 0.7220 | 0.7033 | 0.0187 | 0.4460 | 0.2188 | 1.0000 | 0.3008 | 5 | 2 |
| roc_auc | ExactGBDT_Density | 0.7220 | 0.7033 | 0.0187 | 0.4460 | 0.2188 | 1.0000 | 0.3008 | 5 | 2 |
| roc_auc | HistGBDT | 0.7220 | 0.6883 | 0.0337 | 0.7440 | 0.0156 | 0.1719 | 0.0344 | 7 | 0 |
| roc_auc | HistGBDT_Density | 0.7220 | 0.6883 | 0.0337 | 0.7440 | 0.0156 | 0.1719 | 0.0344 | 7 | 0 |
| roc_auc | J48_DecisionTree | 0.7220 | 0.6798 | 0.0422 | 0.4190 | 0.3750 | 1.0000 | 0.3750 | 5 | 2 |
| roc_auc | LogisticRegression | 0.7220 | 0.6954 | 0.0266 | 0.6510 | 0.1094 | 0.6562 | 0.2005 | 5 | 2 |
| roc_auc | NaiveBayes | 0.7220 | 0.7419 | -0.0199 | -0.4810 | 0.2969 | 1.0000 | 0.3266 | 2 | 5 |
| roc_auc | RandomForest | 0.7220 | 0.6749 | 0.0471 | 1.4240 | 0.0156 | 0.1719 | 0.0344 | 7 | 0 |
| roc_auc | Unsup_InvLOC | 0.7220 | 0.5000 | 0.2220 | 1.8610 | 0.0156 | 0.1719 | 0.0344 | 7 | 0 |
| roc_auc | ZeroR | 0.7220 | 0.5000 | 0.2220 | 1.8610 | 0.0156 | 0.1719 | 0.0344 | 7 | 0 |
| brier | CBS_Plus | 0.2904 | 0.2692 | -0.0212 | -0.6090 | 0.0312 | 0.2812 | 0.1146 | 1 | 6 |
| brier | ExactGBDT | 0.2904 | 0.2958 | 0.0055 | 0.3820 | 0.3750 | 1.0000 | 0.7366 | 4 | 3 |
| brier | ExactGBDT_Density | 0.2904 | 0.2958 | 0.0055 | 0.3820 | 0.3750 | 1.0000 | 0.7366 | 4 | 3 |
| brier | HistGBDT | 0.2904 | 0.3013 | 0.0109 | 0.8730 | 0.0156 | 0.1719 | 0.0859 | 7 | 0 |
| brier | HistGBDT_Density | 0.2904 | 0.3013 | 0.0109 | 0.8730 | 0.0156 | 0.1719 | 0.0859 | 7 | 0 |
| brier | J48_DecisionTree | 0.2904 | 0.2909 | 0.0005 | 0.0110 | 0.9375 | 1.0000 | 1.0000 | 3 | 4 |
| brier | LogisticRegression | 0.2904 | 0.2811 | -0.0093 | -0.2480 | 0.8125 | 1.0000 | 0.9931 | 4 | 3 |
| brier | NaiveBayes | 0.2904 | 0.3549 | 0.0646 | 0.4240 | 0.4688 | 1.0000 | 0.7366 | 4 | 3 |
| brier | RandomForest | 0.2904 | 0.2912 | 0.0008 | 0.0240 | 0.8125 | 1.0000 | 0.9931 | 4 | 3 |
| brier | Unsup_InvLOC | 0.2904 | 0.2500 | -0.0404 | -0.3020 | 1.0000 | 1.0000 | 1.0000 | 4 | 3 |
| brier | ZeroR | 0.2904 | 0.4086 | 0.1182 | 0.3560 | 0.4688 | 1.0000 | 0.7366 | 4 | 3 |
