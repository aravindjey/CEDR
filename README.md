# Beyond Accuracy and Data Leakage in Software Defect Prediction: Calibrated Effort-Aware Defect Density Ranking (`CEDR`)

Complete, reproducible research repository auditing and extending V. Bobade and C. Puri (*IEEE ICMLAS 2025*, DOI: `10.1109/ICMLAS64557.2025.10968410`).

## Repository Layout
- `configs/benchmark_v1.yaml` — Frozen experimental configuration (10 seeds, 3 regimes, CEDR hyperparameters).
- `data/` — Dataset provenance ([data/README.md](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/data/README.md)), checksums, and download script (`download_promise_datasets.py`).
- `src/` — Modular Python package (`data/datasets.py`, `features/transforms.py`, `models/cedr.py`, `models/baselines.py`, `evaluation/metrics.py`).
- `tests/test_integrity.py` — Automated `pytest` suite verifying Shepperd cleaning, split disjointness, determinism, effort-aware invariants, and zero test leakage (`6/6 PASSED`).
- `experiments/` — Reproducible scripts for data-quality audit, Phase 2 reproduction, 10-seed benchmark (4,080 runs), 5-seed ablations (1,080 runs), paired statistical verification (165 tests), 300-DPI figures/tables, and manuscript verification.
- `results/v1_frozen/` — Frozen benchmark manifest (`final_experiment_manifest.csv`), ablations, sensitivity sweeps, and paired statistical tests.
- `research/` — Verified 55-paper OpenAlex literature DB, Phase 2 audit & reproduction reports, Phase 3 gap analysis, CEDR mathematical architecture, Phase 10 peer-review audit, and Phase 11 publication package (`final_manuscript.md`, `final_manuscript.tex`, 5 300-DPI figures, 4 tables).

## Exact End-to-End Reproduction Commands
```bash
# 1. Create environment & install pinned dependencies
uv venv --python python3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Download & verify PROMISE datasets
.venv/bin/python data/download_promise_datasets.py

# 3. Run automated unit & zero-leakage integrity tests
PYTHONPATH=. .venv/bin/pytest -v

# 4. Run Phase 2 forensic data-quality audit & 9-model baseline reproduction
.venv/bin/python experiments/audit_data_quality.py
.venv/bin/python experiments/reproduce_baseline.py

# 5. Run Phase 6 10-seed multi-regime comparative benchmark (4,080 runs)
PYTHONPATH=. .venv/bin/python experiments/run_benchmark.py

# 6. Run Phase 7 multi-seed ablations & alpha-sensitivity sweep (1,080 + 216 runs)
PYTHONPATH=. .venv/bin/python experiments/run_ablations.py

# 7. Run Phase 8 paired statistical verification & leakage audit
PYTHONPATH=. .venv/bin/python experiments/run_stats_and_leakage.py

# 8. Generate Phase 9 programmatic tables (.csv/.md/.tex) & 300-DPI figures (.png/.pdf)
PYTHONPATH=. .venv/bin/python experiments/generate_figures_and_tables.py

# 9. Build & verify Phase 11 1-to-1 IEEEtran LaTeX + Markdown manuscripts
PYTHONPATH=. .venv/bin/python experiments/build_and_verify_manuscript.py
```
