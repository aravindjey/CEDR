# Dataset Provenance, Schemas, and Licenses

All datasets are public, canonical **PROMISE Software Engineering Repository** benchmarks downloaded verbatim to `data/raw/` with SHA-256 checksums recorded in [dataset_manifest.json](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/data/dataset_manifest.json).

## 1. NASA MDP / PROMISE Static-Metric Suite (`data/raw/nasa_promise/`)
- **Datasets (7):** `jm1` (10,885 modules), `kc1` (2,109), `pc3` (1,563), `pc4` (1,458), `pc1` (1,109), `kc2` (522), `mw1` (403) — **18,049 total software modules**.
- **Source:** OpenML v1 archives of the original NASA Metrics Data Program / PROMISE repository (`openml.org/data/v1/download/...`).
- **Features:** 21–37 static code metrics (McCabe cyclomatic complexity, Halstead volume/difficulty/effort/time, branch counts, and lines of code `loc` / `LOC_TOTAL`).
- **Target:** Binary defect indicator (`defects` / `problems` / `c` $\in \{0, 1\}$).
- **Known Data-Quality Issues:** Documented by Shepperd et al. (*IEEE TSE*, 2013) and independently verified in [data_quality_audit.csv](file:///Users/arav/Desktop/ASHWIN%20PAPER%20/research/reproduction/data_quality_audit.csv) (up to 42.53% exact duplicate rows in `kc1` and 22.61% conflicting feature-label contradictions in `kc2`).
- **License / Usage:** Public Domain (NASA MDP / PROMISE open research data).

## 2. PROMISE Jureczko Multi-Release Object-Oriented Suite (`data/raw/promise_oop/`)
- **Projects & Releases (27 releases across 8 Java projects):**
  - `ant` (1.3, 1.4, 1.5, 1.6, 1.7)
  - `camel` (1.0, 1.2, 1.4, 1.6)
  - `jedit` (3.2, 4.0, 4.1, 4.2, 4.3)
  - `lucene` (2.0, 2.2, 2.4)
  - `poi` (1.5, 2.0, 2.5, 3.0)
  - `xalan` (2.4, 2.5, 2.6, 2.7)
  - `xerces` (1.2, 1.3)
  - `ivy` (1.1)
- **Source:** Tera-PROMISE Jureczko bug-data archive (`github.com/feiwww/PROMISE-backup/tree/master/bug-data`).
- **Features:** Identical 20 Chidamber–Kemerer (CK) and object-oriented static metrics (`wmc, dit, noc, cbo, rfc, lcom, ca, ce, npm, lcom3, loc, dam, moa, mfa, cam, ic, cbm, amc, max_cc, avg_cc`).
- **Target:** Post-release bug count (`bug`), binarized strictly as $y = \mathbb{I}[\text{bug} > 0]$.
- **Evaluation Utility:** Enables authentic **cross-release temporal shift** ($v_t \to v_{t+1}$, 19 chronological release pairs) and **leave-one-project-out cross-project shift** across shared feature schemas.
- **License / Usage:** Public research archive (PROMISE Repository, Jureczko & Madeyski 2010).

## Reproduction Script
Re-run dataset verification/download via:
```bash
.venv/bin/python data/download_promise_datasets.py
```
