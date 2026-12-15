# Project Status — Software Defect Prediction Audit & Extension (`CEDR`)

**Foundational Paper:** Bobade & Puri (2025), *Improving Software Defects Detection: An In-Depth Analysis of Machine Learning Methods and Static Analysis Tools for Greater Accuracy*, IEEE ICMLAS 2025, pp. 502–507, DOI: `10.1109/ICMLAS64557.2025.10968410`.

| Phase | Description | Status | Key Artifacts |
|---|---|---|---|
| Phase 1 | Setup, Environment Profiling & Literature Foundation | **DONE** | `requirements.txt`, `research/literature/literature_database.csv` (55 papers), `research/literature/literature_review.md` |
| Phase 2 | Forensic Paper-vs-Code Audit & Baseline Reproduction | **DONE** | `data/`, `data_quality_audit.csv`, `original_code_audit.md`, `baseline_results.csv`, `reproduction_report.md` |
| Phase 3 | Research Gap Analysis & Direction Selection | **DONE** | `research/research_gap_analysis.md` (Direction A: `CEDR` selected) |
| Phase 4 | Empirical Failure-Mode Characterization | **DONE** | Quantified duplicate/conflict contamination, leakage inversion, effort-blind collapse, cross-release shift |
| Phase 5 | Proposed Method Design, Formulation & Engineering | **DONE** | `research/architecture/cedr_architecture.md`, `src/`, `configs/benchmark_v1.yaml`, `tests/test_integrity.py` (6/6 PASSED) |
| Phase 6 | Full Multi-Seed Comparative Benchmark & System Profiling | **DONE** | `results/v1_frozen/final_experiment_manifest.csv` (4,080 verified runs, 0 failures) |
| Phase 7 | Ablations, Sensitivity & Error/Interpretability Analysis | **DONE** | `results/v1_frozen/ablations/ablation_results.csv` (1,080 runs), `alpha_sensitivity.csv` (216 rows) |
| Phase 8 | Rigorous Statistical & Leakage Verification | **DONE** | `results/v1_frozen/statistical_tests.csv` (165 tests), `final_statistical_analysis.md`, `final_leakage_audit.md` |
| Phase 9 | Programmatic Figures & Tables | **DONE** | 5 × 300-DPI PNG/PDF figures (visually verified) + 4 programmatic tables (`.csv/.md/.tex`) |
| Phase 10 | Independent Skeptical Peer-Review Audit | **DONE** | `research/publication/peer_review_audit.md` (Verdict: **SCIENTIFICALLY DEFENSIBLE**) |
| Phase 11 | Publication-Ready IEEE Manuscript & Submission Package | **DONE** | `final_manuscript.md`, `final_manuscript.tex`, `final_reference_audit.md`, `final_journal_recommendation.md`, `final_submission_checklist.md`, `README.md` |
