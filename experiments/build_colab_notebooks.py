"""Generate 3 professor-ready, self-contained Google Colab notebooks in notebooks/."""
from __future__ import annotations

import json
from pathlib import Path

NB_DIR = Path("notebooks")
NB_DIR.mkdir(parents=True, exist_ok=True)


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


def make_notebook(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {"provenance": []},
        },
        "cells": cells,
    }


SETUP_CELL = """import os, sys, subprocess
from pathlib import Path

# Automatically clone repo if running inside Google Colab
if not Path("src/models/cedr.py").exists():
    if not Path("CEDR").exists():
        subprocess.run(["git", "clone", "https://github.com/aravindjey/CEDR.git"], check=True)
    os.chdir("CEDR")

sys.path.insert(0, os.getcwd())
print("Working directory:", os.getcwd())
print("Files ready:", sorted([p.name for p in Path(".").iterdir() if not p.name.startswith(".")]))"""


def build_nb1() -> dict:
    badge = "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aravindjey/CEDR/blob/main/notebooks/01_Data_Audit_and_Leakage_Demo.ipynb)"
    cells = [
        md_cell(f"""# Notebook 1: Forensic Audit of Bobade & Puri (IEEE ICMLAS 2025)
{badge}

**Purpose:** Live classroom / faculty walkthrough demonstrating *why* classical Weka-style Software Defect Prediction (SDP) benchmarks on PROMISE datasets produce misleading results—and why strict sanitization and effort-aware evaluation are required.

**What this notebook demonstrates live:**
1. **Data-Quality Contamination (`D1`, `D2`, `D6`):** Up to **42.53% exact duplicate rows** (`kc1`) and **22.61% contradictory feature-label rows** (`kc2`).
2. **Pre-Split Leakage Inflation & Ranking Inversion (`D4`):** Applying scaling + feature selection + SMOTE *before* train/test splitting inflates `RandomForest` and `k-NN` massively and inverts the true winner.
3. **Accuracy / `ZeroR` Paradox (`D3`) & Effort-Blind Collapse (`D5`):** Why 84% Accuracy at `0.0` MCC and `Popt20 = 0.20` fail real QA teams."""),
        code_cell(SETUP_CELL),
        md_cell("## 1. Load & Inspect the Forensic Data-Quality Audit Across All 34 Datasets"),
        code_cell("""import pandas as pd
import matplotlib.pyplot as plt

dq = pd.read_csv("research/reproduction/data_quality_audit.csv")
nasa_dq = dq[dq["suite"] == "nasa_promise"].copy()
display(nasa_dq[["dataset", "n_rows", "n_features", "defect_rate", "zeror_accuracy",
                 "pct_exact_dups", "pct_conflicting_rows", "n_nonpos_loc"]])

fig, ax = plt.subplots(figsize=(8, 4))
s = nasa_dq.sort_values("pct_exact_dups")
y = range(len(s))
ax.barh([i + 0.18 for i in y], s["pct_exact_dups"], height=0.35, color="#D55E00", label="Exact duplicates (%)")
ax.barh([i - 0.18 for i in y], s["pct_conflicting_rows"], height=0.35, color="#CC79A7", label="Conflicting labels (%)")
ax.set_yticks(list(y))
ax.set_yticklabels(s["dataset"].str.upper())
ax.set_xlabel("Percentage of Raw Rows (%)")
ax.set_title("NASA/PROMISE Data-Quality Contamination (Shepperd et al. 2013 Audit)")
ax.legend()
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()"""),
        md_cell("## 2. Live Side-by-Side Experiment: Leaky Pre-Split Workflow vs. Sanitized In-Fold Pipeline\nRun a live 5-fold CV comparison on `kc1` (which has 42.5% duplicates and 12.0% conflicting labels) to show how pre-split leakage inflates scores."),
        code_cell("""import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, matthews_corrcoef
from imblearn.over_sampling import SMOTE

from src.data.datasets import load_nasa_dataset, parse_binary_target
from src.evaluation.metrics import effort_aware_metrics

# Load raw KC1 vs Shepperd-cleaned KC1
raw_df = pd.read_csv("data/raw/nasa_promise/kc1.csv")
y_raw = parse_binary_target(raw_df.iloc[:, -1])
X_raw = raw_df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
loc_raw = np.maximum(raw_df["loc"].fillna(1.0).to_numpy(dtype=float), 1.0)

clean_ds = load_nasa_dataset("kc1")
print(f"KC1 Raw rows: {len(y_raw)}  -->  Shepperd-Cleaned rows: {len(clean_ds.y)} "
      f"(dropped {clean_ds.n_dropped_conflicts} conflicts, {clean_ds.n_dropped_duplicates} duplicates)")

models = {
    "ZeroR": lambda: DummyClassifier(strategy="most_frequent"),
    "LazyIBK_KNN": lambda: KNeighborsClassifier(n_neighbors=5),
    "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
}

rows = []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# (A) Leaky regime: raw data + global scale + global SMOTE BEFORE CV split
X_imp = SimpleImputer(strategy="median").fit_transform(X_raw)
X_sc = StandardScaler().fit_transform(X_imp)
X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_sc, y_raw)
loc_sm = np.concatenate([loc_raw, np.full(len(y_sm) - len(y_raw), np.median(loc_raw))])

for name, fn in models.items():
    accs, aucs, mccs, popts = [], [], [], []
    for tr, te in skf.split(X_sm, y_sm):
        m = fn().fit(X_sm[tr], y_sm[tr])
        p = m.predict_proba(X_sm[te])[:, 1]
        pred = m.predict(X_sm[te])
        accs.append(accuracy_score(y_sm[te], pred))
        aucs.append(roc_auc_score(y_sm[te], p))
        mccs.append(matthews_corrcoef(y_sm[te], pred))
        _, popt, _ = effort_aware_metrics(y_sm[te], p, loc_sm[te])
        popts.append(popt)
    rows.append({"Regime": "Uncleaned + Leaky", "Model": name, "Accuracy": np.mean(accs),
                 "ROC-AUC": np.mean(aucs), "MCC": np.mean(mccs), "Popt20": np.mean(popts)})

# (B) Sanitized regime: Shepperd-cleaned + strictly in-fold Pipeline
for name, fn in models.items():
    accs, aucs, mccs, popts = [], [], [], []
    for tr, te in skf.split(clean_ds.X, clean_ds.y):
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", fn())])
        pipe.fit(clean_ds.X[tr], clean_ds.y[tr])
        p = pipe.predict_proba(clean_ds.X[te])[:, 1]
        pred = pipe.predict(clean_ds.X[te])
        accs.append(accuracy_score(clean_ds.y[te], pred))
        aucs.append(roc_auc_score(clean_ds.y[te], p))
        mccs.append(matthews_corrcoef(clean_ds.y[te], pred))
        _, popt, _ = effort_aware_metrics(clean_ds.y[te], p, clean_ds.loc[te])
        popts.append(popt)
    rows.append({"Regime": "Shepperd + Sanitized", "Model": name, "Accuracy": np.mean(accs),
                 "ROC-AUC": np.mean(aucs), "MCC": np.mean(mccs), "Popt20": np.mean(popts)})

res_df = pd.DataFrame(rows).round(4)
display(res_df)"""),
        md_cell("## 3. Full 7-Dataset Reproduction Summary (All 9 Bobade & Puri Classifiers)\nInspect the frozen 378-run reproduction showing how `RandomForest` drops from `0.8162 -> 0.2949` MCC and `LogisticRegression` becomes #1 when sanitized—yet collapses to `0.2030` `Popt20`!"),
        code_cell("""base = pd.read_csv("research/reproduction/baseline_results.csv")
summary = base.groupby(["regime", "model"])[["accuracy", "roc_auc", "pr_auc", "mcc", "recall_at_20loc", "popt20"]].mean().round(4)
display(summary)"""),
    ]
    return make_notebook(cells)


def build_nb2() -> dict:
    badge = "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aravindjey/CEDR/blob/main/notebooks/02_CEDR_Training_and_Live_Walkthrough.ipynb)"
    cells = [
        md_cell(f"""# Notebook 2: How CEDR Is Trained — Live Step-by-Step Walkthrough
{badge}

**Purpose:** Live walkthrough showing your faculty advisor *exactly* how **CEDR (Calibrated Effort-Aware Defect Density Ranker)** is trained, verified for zero data leakage, and evaluated against baselines on both **Within-Project** and **Cross-Release Temporal Shift** tasks.

**CEDR 5-Stage Strictly In-Fold Pipeline (`src/models/cedr.py`):**
1. **Shepperd Cleaning & `LOC >= 1` Sanitization** (`src/data/datasets.py`)
2. **In-Fold Preprocessing:** `MedianImputer` → `SignedLog1pTransformer` → `StandardScaler`
3. **5-Fold Inner OOF Heterogeneous Stacking:** `HistGBDT` + `ExactGBDT` + `L2-LogisticRegression` combined via non-negative log-odds stacking
4. **Cross-Fitted Post-Hoc Calibration:** Selects `Platt` vs. `Isotonic` vs. `Identity` strictly by inner OOF Brier score
5. **Defect-Density Prioritization & MCC Thresholding:** Ranks modules by `p_cal(x) / LOC^alpha` (`alpha = 1.0` default) and tunes `tau*` on inner OOF MCC."""),
        code_cell(SETUP_CELL),
        md_cell("## 1. Run Automated Zero-Leakage & Perturbation Integrity Tests (`pytest -v`)\nBefore training any model, prove live that all 6 unit tests (Shepperd cleaning, disjoint splits, effort-aware invariants, determinism, and adversarial test-row perturbation invariance at `1e-12`) pass."),
        code_cell("""import subprocess, sys
out = subprocess.run([sys.executable, "-m", "pytest", "-v", "tests/test_integrity.py"], capture_output=True, text=True)
print(out.stdout)
if out.returncode != 0:
    print(out.stderr)"""),
        md_cell("## 2. Live Training of CEDR on Within-Project NASA (`kc1`) & Inspecting Learned Internals"),
        code_cell("""import time, pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data.datasets import load_nasa_dataset, assert_disjoint_indices
from src.models.cedr import CEDRModel
from src.models.baselines import build_all_competitors
from src.evaluation.metrics import compute_all_metrics

ds = load_nasa_dataset("kc1")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tr_idx, te_idx = next(skf.split(ds.X, ds.y))
assert_disjoint_indices(tr_idx, te_idx)

# Train CEDR (fixed physical density alpha=1.0 vs nested alpha*)
t0 = time.perf_counter()
cedr = CEDRModel(seed=42, inner_splits=5).fit(ds.X[tr_idx], ds.y[tr_idx], ds.loc[tr_idx])
fit_ms = (time.perf_counter() - t0) * 1000

print(f"CEDR trained in {fit_ms:.1f} ms | Serialized footprint: {len(pickle.dumps(cedr))/1024:.1f} KB")
print(f"  Selected calibrator (via inner OOF Brier): {cedr.calibrator_type_}")
print(f"  Learned effort elasticity alpha*:          {cedr.alpha_}")
print(f"  Learned MCC threshold tau*:                {cedr.threshold_:.3f}")
if cedr.meta_combiner_ is not None:
    print(f"  Log-odds stack weights [HistGBDT, ExactGBDT, LR]: {np.round(cedr.meta_combiner_.coef_[0], 3)}")

# Compare live against key baselines on the exact same test fold
competitors = build_all_competitors(seed=42)
compare_list = ["LogisticRegression", "RandomForest", "ExactGBDT", "CBS_Plus", "Unsup_InvLOC", "ExactGBDT_Density"]
rows = []
curves = {}

for mname in compare_list + ["CEDR"]:
    mdl = cedr if mname == "CEDR" else competitors[mname].fit(ds.X[tr_idx], ds.y[tr_idx], ds.loc[tr_idx])
    p = mdl.predict_proba(ds.X[te_idx])
    s = mdl.predict_ranking_score(ds.X[te_idx], ds.loc[te_idx])
    met = compute_all_metrics(ds.y[te_idx], p, s, ds.loc[te_idx], threshold=mdl.threshold_)
    met["Model"] = mname
    met["Size_KB"] = round(len(pickle.dumps(mdl)) / 1024.0, 1)
    rows.append(met)
    curves[mname] = s

df_live = pd.DataFrame(rows)[["Model", "roc_auc", "mcc", "brier", "ece", "recall_at_20loc", "popt20", "Size_KB"]].round(4)
display(df_live.sort_values("popt20", ascending=False))"""),
        md_cell("## 3. Live Effort-Aware QA Inspection Curve (Cumulative % Defects Found vs. % LOC Inspected)\nThis visual makes it immediately obvious to any reviewer why CEDR saves massive QA effort at the 20% LOC budget!"),
        code_cell("""import matplotlib.pyplot as plt

y_te = ds.y[te_idx].astype(float)
e_te = ds.loc[te_idx].astype(float)

fig, ax = plt.subplots(figsize=(8.2, 4.8))
styles = {
    "CEDR": ("#0072B2", "-", 2.6),
    "ExactGBDT_Density": ("#009E73", "--", 1.8),
    "Unsup_InvLOC": ("#D55E00", "-.", 1.8),
    "RandomForest": ("#E69F00", ":", 2.0),
    "LogisticRegression": ("#CC79A7", ":", 2.0),
}

for mname, (col, ls, lw) in styles.items():
    order = np.lexsort((e_te, -curves[mname]))
    cum_e = np.concatenate([[0], np.cumsum(e_te[order]) / e_te.sum()])
    cum_y = np.concatenate([[0], np.cumsum(y_te[order]) / y_te.sum()])
    ax.plot(cum_e * 100, cum_y * 100, color=col, linestyle=ls, linewidth=lw, label=mname)

# Oracle upper bound
opt_order = np.lexsort((e_te, -y_te))
ax.plot(np.concatenate([[0], np.cumsum(e_te[opt_order]) / e_te.sum()]) * 100,
        np.concatenate([[0], np.cumsum(y_te[opt_order]) / y_te.sum()]) * 100,
        color="#222222", linestyle="--", linewidth=1.1, alpha=0.6, label="Oracle (Optimal)")

ax.axvline(20, color="red", linestyle="--", linewidth=1.2, alpha=0.7, label="20% LOC QA Budget")
ax.set_xlim(0, 100)
ax.set_ylim(0, 105)
ax.set_xlabel("Cumulative Inspection Effort (% of Total LOC)")
ax.set_ylabel("Cumulative Defects Detected (% of Total Bugs)")
ax.set_title("Live Effort-Aware QA Inspection Curve on NASA KC1 (Test Fold)")
ax.legend(loc="lower right")
ax.grid(True, linestyle="--", alpha=0.35)
plt.tight_layout()
plt.show()"""),
        md_cell("## 4. Live Cross-Release Temporal Shift Demo (`jedit-4.2 -> jedit-4.3`)\nWatch how `Unsup_InvLOC` collapses to ~`0.01` `Popt20` when bugs live in non-trivial modules, while `CEDR` maintains strong detection!"),
        code_cell("""from src.data.datasets import load_oop_release

d_tr = load_oop_release("jedit", "jedit-4.2")
d_te = load_oop_release("jedit", "jedit-4.3")
print(f"Train jedit-4.2: n={len(d_tr.y)}, defect_rate={d_tr.y.mean():.3f}")
print(f"Test  jedit-4.3: n={len(d_te.y)}, defect_rate={d_te.y.mean():.3f}  (severe prior shift!)")

comps = build_all_competitors(seed=42)
comps["CEDR"] = CEDRModel(seed=42, inner_splits=5)
cr_rows = []
for mname in ["CEDR", "ExactGBDT_Density", "RandomForest", "LogisticRegression", "Unsup_InvLOC"]:
    mdl = comps[mname].fit(d_tr.X, d_tr.y, d_tr.loc)
    p = mdl.predict_proba(d_te.X)
    s = mdl.predict_ranking_score(d_te.X, d_te.loc)
    m = compute_all_metrics(d_te.y, p, s, d_te.loc, threshold=mdl.threshold_)
    m["Model"] = mname
    cr_rows.append(m)

display(pd.DataFrame(cr_rows)[["Model", "roc_auc", "mcc", "brier", "recall_at_20loc", "popt20"]].round(4))"""),
    ]
    return make_notebook(cells)


def build_nb3() -> dict:
    badge = "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aravindjey/CEDR/blob/main/notebooks/03_Full_Results_Stats_and_Ablations_Explorer.ipynb)"
    cells = [
        md_cell(f"""# Notebook 3: Interactive Explorer — 4,080 Benchmark Runs, 1,080 Ablations & 165 Statistical Tests
{badge}

**Purpose:** Interactive dashboard for your faculty advisor to inspect EVERY frozen number from our paper—directly loaded from `results/v1_frozen/` with zero fabrication."""),
        code_cell(SETUP_CELL),
        md_cell("## 1. Load Frozen Experiment Manifest (4,080 Runs, 0 Failures) & Main 3-Regime Summary"),
        code_cell("""import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

manifest = pd.read_csv("results/v1_frozen/final_experiment_manifest.csv")
print(f"Total frozen runs: {len(manifest)} | OK runs: {(manifest['status']=='OK').sum()} | Seeds: {sorted(manifest['seed'].unique())}")

summary = (
    manifest.groupby(["regime", "model"])[
        ["roc_auc", "pr_auc", "mcc", "brier", "ece", "recall_at_20loc", "popt20", "fit_time_ms", "model_size_kb"]
    ]
    .mean()
    .round(4)
)
display(summary)"""),
        md_cell("## 2. Inspect Task-Level Paired Statistical Tests (Exact Wilcoxon, Holm-Bonferroni & BH-FDR)"),
        code_cell("""stats_df = pd.read_csv("results/v1_frozen/statistical_tests.csv")
print(f"Total paired statistical tests: {len(stats_df)}")
for reg in ["within_project", "cross_release", "cross_project_lopo"]:
    print(f"\\n=== {reg.upper()} — Popt20 (CEDR vs Baselines) ===")
    sub = stats_df[(stats_df["regime"] == reg) & (stats_df["metric"] == "popt20")]
    display(sub[["baseline", "cedr_mean", "baseline_mean", "delta_favors_cedr",
                 "hedges_gz", "wilcoxon_p", "holm_family_w_p", "bh_fdr_w_q", "wins", "losses"]])"""),
        md_cell("## 3. Inspect 1,080-Run Ablation Study & Honest Negative Finding (`alpha = 1.0` > nested `alpha*`)"),
        code_cell("""ab = pd.read_csv("results/v1_frozen/ablations/ablation_results.csv")
ab_sum = ab.groupby(["regime", "variant"])[["roc_auc", "mcc", "brier", "ece", "recall_at_20loc", "popt20"]].mean().round(4)
display(ab_sum)"""),
        md_cell("## 4. Display All 6 Publication-Grade 300-DPI Figures Directly in Colab"),
        code_cell("""fig_files = [
    ("Fig 1: CEDR Overall Architecture", "research/publication/final_figures/fig0_cedr_architecture.png"),
    ("Fig 2: Forensic Data-Quality & Leakage Audit", "research/publication/final_figures/fig1_leakage_audit.png"),
    ("Fig 3: Multi-Regime Pareto Frontier", "research/publication/final_figures/fig2_pareto_frontier.png"),
    ("Fig 4: Per-Release Cross-Release Heatmap", "research/publication/final_figures/fig3_cross_release_heatmap.png"),
    ("Fig 5: Ablations & Alpha-Sensitivity Curve", "research/publication/final_figures/fig4_ablations_and_alpha.png"),
    ("Fig 6: Calibration & Memory Footprint", "research/publication/final_figures/fig5_efficiency_and_calibration.png"),
]
for title, fp in fig_files:
    print(f"\\n--- {title} ---")
    display(Image(filename=fp, width=850))"""),
    ]
    return make_notebook(cells)


def main() -> None:
    specs = [
        ("01_Data_Audit_and_Leakage_Demo.ipynb", build_nb1()),
        ("02_CEDR_Training_and_Live_Walkthrough.ipynb", build_nb2()),
        ("03_Full_Results_Stats_and_Ablations_Explorer.ipynb", build_nb3()),
    ]
    for fname, nb in specs:
        out = NB_DIR / fname
        out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
        print(f"[OK] Created {out} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
