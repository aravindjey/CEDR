"""Phase 2 Baseline Reproduction of Bobade & Puri (2025) across 7 NASA/PROMISE datasets.

Compares the exact 9 classifiers named in Bobade & Puri (ICMLAS 2025):
  ZeroR, Decision Stump, Naive Bayes, Logistic Regression, J48 (Decision Tree),
  Lazy IBK (k-NN), SVM, MLP, Random Forest

Evaluated under two controlled regimes across 5 random seeds x 5-fold CV:
  1. 'uncleaned_leaky': Raw NASA/PROMISE data (duplicates + conflicts kept) with
     pre-split global scaling, global MI feature selection, and global SMOTE (common Weka pitfall).
  2. 'sanitized': Shepperd-cleaned (deduplicated, conflicting rows removed) with
     strictly in-fold imputation, scaling, and feature selection (zero leakage).
"""
from __future__ import annotations

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

NASA_DIR = Path("data/raw/nasa_promise")
SEEDS = [42, 43, 44]
N_SPLITS = 5


def parse_binary_target(series: pd.Series) -> np.ndarray:
    s = series.astype(str).str.strip().str.lower()
    if set(s.unique()).issubset({"true", "false", "yes", "no", "y", "n", "1", "0", "1.0", "0.0"}):
        return s.isin({"true", "yes", "y", "1", "1.0"}).astype(int).to_numpy()
    num = pd.to_numeric(series, errors="coerce").fillna(0)
    return (num > 0).astype(int).to_numpy()


def effort_aware_metrics(y_true: np.ndarray, scores: np.ndarray, loc: np.ndarray, budget: float = 0.20) -> tuple[float, float]:
    """Compute Recall@20%LOC and normalized Popt20 (Mende & Koschke 2010 / Kamei et al. 2013)."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    e = np.maximum(np.asarray(loc, dtype=float), 1.0)
    total_defects = y.sum()
    total_effort = e.sum()
    if total_defects <= 0 or total_effort <= 0:
        return 0.0, 0.0

    def auc_at_budget(order: np.ndarray) -> tuple[float, float]:
        e_ord = e[order]
        y_ord = y[order]
        cum_e = np.cumsum(e_ord) / total_effort
        cum_y = np.cumsum(y_ord) / total_defects
        x = np.concatenate([[0.0], cum_e])
        yv = np.concatenate([[0.0], cum_y])
        # Interpolate at budget
        rec_b = float(np.interp(budget, x, yv))
        mask = x <= budget
        xb = np.concatenate([x[mask], [budget]])
        yb = np.concatenate([yv[mask], [rec_b]])
        area = float(np.trapezoid(yb, xb))
        return rec_b, area

    # Model ranking (descending score; tie-break by smaller LOC)
    order_model = np.lexsort((e, -s))
    rec20, area_m = auc_at_budget(order_model)

    # Optimal ranking: defective modules first ordered by smallest LOC
    order_opt = np.lexsort((e, -y))
    _, area_opt = auc_at_budget(order_opt)

    # Worst ranking: non-defective first ordered by largest LOC
    order_worst = np.lexsort((-e, y))
    _, area_worst = auc_at_budget(order_worst)

    denom = area_opt - area_worst
    popt20 = 1.0 - (area_opt - area_m) / denom if denom > 1e-12 else 0.0
    return rec20, float(np.clip(popt20, 0.0, 1.0))


def clean_shepperd(X: pd.DataFrame, y: np.ndarray, loc: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Shepperd et al. (2013) cleaning: drop conflicting rows and exact duplicates."""
    df_tmp = X.copy()
    df_tmp["_y"] = y
    df_tmp["_loc"] = loc
    feat_cols = list(X.columns)

    # Impute sentinel temporarily for grouping
    key_df = X.fillna(-999999.0)
    df_tmp["_key"] = list(map(tuple, key_df.to_numpy()))

    # Remove conflicting labels
    nunique_y = df_tmp.groupby("_key")["_y"].transform("nunique")
    df_tmp = df_tmp[nunique_y == 1]

    # Deduplicate exact feature vectors
    df_tmp = df_tmp.drop_duplicates(subset=["_key"], keep="first")

    X_clean = df_tmp[feat_cols].reset_index(drop=True)
    y_clean = df_tmp["_y"].to_numpy(dtype=int)
    loc_clean = np.maximum(df_tmp["_loc"].fillna(1.0).to_numpy(dtype=float), 1.0)
    return X_clean, y_clean, loc_clean


def get_bobade_models(seed: int) -> dict[str, object]:
    """The 9 Weka-equivalent classifiers evaluated in Bobade & Puri (2025)."""
    return {
        "ZeroR": DummyClassifier(strategy="most_frequent"),
        "DecisionStump": DecisionTreeClassifier(max_depth=1, random_state=seed),
        "NaiveBayes": GaussianNB(),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed),
        "J48_DecisionTree": DecisionTreeClassifier(criterion="entropy", ccp_alpha=0.005, random_state=seed),
        "LazyIBK_KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM_RBF": SVC(kernel="rbf", probability=True, random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, early_stopping=True, random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
    }


def evaluate_dataset(csv_path: Path) -> list[dict]:
    df = pd.read_csv(csv_path)
    ds_name = csv_path.stem
    target_col = df.columns[-1]
    y_raw = parse_binary_target(df[target_col])
    feat_cols = [c for c in df.columns if c != target_col]
    X_raw = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    loc_col = next((c for c in ["loc", "LOC_TOTAL", "LOC_EXECUTABLE"] if c in X_raw.columns), feat_cols[0])
    loc_raw = np.maximum(X_raw[loc_col].fillna(1.0).to_numpy(dtype=float), 1.0)

    X_clean, y_clean, loc_clean = clean_shepperd(X_raw, y_raw, loc_raw)
    k_feat = max(5, X_raw.shape[1] // 2)

    results = []

    for regime in ("uncleaned_leaky", "sanitized"):
        for seed in SEEDS:
            skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            models = get_bobade_models(seed)

            if regime == "uncleaned_leaky":
                # Deliberately replicate common Weka-style pre-split leakage:
                # raw data (with duplicates/conflicts) + global impute/scale + global MI + global SMOTE
                imp = SimpleImputer(strategy="median")
                X_imp = imp.fit_transform(X_raw)
                X_sc = StandardScaler().fit_transform(X_imp)
                sel = SelectKBest(
                    score_func=lambda a, b: mutual_info_classif(a, b, random_state=seed),
                    k=min(k_feat, X_sc.shape[1]),
                )
                X_sel = sel.fit_transform(X_sc, y_raw)
                sm = SMOTE(random_state=seed)
                X_work, y_work = sm.fit_resample(X_sel, y_raw)
                # Track synthetic LOC as median LOC for effort-aware reporting
                loc_work = np.concatenate([loc_raw, np.full(len(y_work) - len(y_raw), np.median(loc_raw))])
                splits = list(skf.split(X_work, y_work))
            else:
                X_work = X_clean.to_numpy(dtype=float)
                y_work = y_clean
                loc_work = loc_clean
                splits = list(skf.split(X_work, y_work))

            for mname, clf in models.items():
                fold_metrics = []
                for tr_idx, te_idx in splits:
                    X_tr, X_te = X_work[tr_idx], X_work[te_idx]
                    y_tr, y_te = y_work[tr_idx], y_work[te_idx]
                    loc_te = loc_work[te_idx]

                    if regime == "uncleaned_leaky":
                        est = clf
                    else:
                        est = Pipeline(
                            [
                                ("imp", SimpleImputer(strategy="median")),
                                ("sc", StandardScaler()),
                                (
                                    "fs",
                                    SelectKBest(
                                        score_func=lambda a, b: mutual_info_classif(a, b, random_state=seed),
                                        k=min(k_feat, X_tr.shape[1]),
                                    ),
                                ),
                                ("clf", clf),
                            ]
                        )

                    est.fit(X_tr, y_tr)
                    y_pred = est.predict(X_te)
                    if hasattr(est, "predict_proba"):
                        y_prob = est.predict_proba(X_te)[:, 1]
                    else:
                        y_prob = y_pred.astype(float)

                    acc = accuracy_score(y_te, y_pred)
                    f1 = f1_score(y_te, y_pred, zero_division=0)
                    mcc = matthews_corrcoef(y_te, y_pred)
                    auc = roc_auc_score(y_te, y_prob) if len(np.unique(y_te)) > 1 else 0.5
                    prauc = average_precision_score(y_te, y_prob) if y_te.sum() > 0 else 0.0
                    brier = brier_score_loss(y_te, np.clip(y_prob, 0.0, 1.0))
                    rec20, popt20 = effort_aware_metrics(y_te, y_prob, loc_te, budget=0.20)
                    fold_metrics.append((acc, auc, prauc, f1, mcc, brier, rec20, popt20))

                arr = np.mean(fold_metrics, axis=0)
                results.append(
                    {
                        "dataset": ds_name,
                        "regime": regime,
                        "seed": seed,
                        "model": mname,
                        "n_samples": len(y_work),
                        "accuracy": round(float(arr[0]), 4),
                        "roc_auc": round(float(arr[1]), 4),
                        "pr_auc": round(float(arr[2]), 4),
                        "f1": round(float(arr[3]), 4),
                        "mcc": round(float(arr[4]), 4),
                        "brier": round(float(arr[5]), 4),
                        "recall_at_20loc": round(float(arr[6]), 4),
                        "popt20": round(float(arr[7]), 4),
                    }
                )
    print(f"[DONE] Reproduced 9 models x 2 regimes x {len(SEEDS)} seeds on {ds_name}")
    return results


def main() -> None:
    all_rows = []
    for p in sorted(NASA_DIR.glob("*.csv")):
        all_rows.extend(evaluate_dataset(p))
    out_df = pd.DataFrame(all_rows)
    out_path = Path("research/reproduction/baseline_results.csv")
    out_df.to_csv(out_path, index=False)

    summary = (
        out_df.groupby(["regime", "model"])[
            ["accuracy", "roc_auc", "pr_auc", "f1", "mcc", "brier", "recall_at_20loc", "popt20"]
        ]
        .mean()
        .round(4)
    )
    print("\n=== AGGREGATE SUMMARY ACROSS 7 NASA/PROMISE DATASETS (3 SEEDS x 5-FOLD CV) ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()
