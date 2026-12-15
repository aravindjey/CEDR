"""Phase 9: Programmatic Publication Tables (.csv, .md, .tex) & 300-DPI Figures (.png, .pdf).

Single source of truth: reads exclusively from frozen CSVs in results/v1_frozen/
and research/reproduction/.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = Path("research/publication/final_figures")
TAB_DIR = Path("research/publication/final_tables")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication rcParams (colorblind-friendly Okabe-Ito palette)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#666666"
C_BLACK = "#1A1A1A"

MODEL_LABELS = {
    "CEDR": "CEDR (Ours)",
    "ExactGBDT_Density": "ExactGBDT/LOC",
    "HistGBDT_Density": "HistGBDT/LOC",
    "ExactGBDT": "ExactGBDT",
    "HistGBDT": "HistGBDT",
    "CBS_Plus": "CBS+",
    "Unsup_InvLOC": "Unsup. 1/LOC",
    "RandomForest": "Random Forest",
    "LogisticRegression": "Logistic Reg.",
    "NaiveBayes": "Naive Bayes",
    "J48_DecisionTree": "J48 Tree",
    "ZeroR": "ZeroR",
}


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def save_table(df: pd.DataFrame, stem: str, caption: str, label: str) -> None:
    df.to_csv(TAB_DIR / f"{stem}.csv", index=False)
    (TAB_DIR / f"{stem}.md").write_text(df_to_md(df) + "\n", encoding="utf-8")

    # Clean IEEEtran-compatible LaTeX table
    cols = list(df.columns)
    align = "l" + "r" * (len(cols) - 1)
    tex_lines = [
        r"\begin{table}[!t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\scriptsize",
        f"\\begin{{tabular}}{{{align}}}",
        r"\hline",
        " & ".join(c.replace("_", r"\_").replace("%", r"\%") for c in cols) + r" \\",
        r"\hline",
    ]
    for _, r in df.iterrows():
        vals = [str(r[c]).replace("_", r"\_").replace("%", r"\%") for c in cols]
        tex_lines.append(" & ".join(vals) + r" \\")
    tex_lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / f"{stem}.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def generate_tables(
    dq: pd.DataFrame,
    base: pd.DataFrame,
    manifest: pd.DataFrame,
    stats_df: pd.DataFrame,
    ab: pd.DataFrame,
) -> None:
    # Table 1: NASA/PROMISE Data Quality Audit
    t1 = dq[dq["suite"] == "nasa_promise"][
        ["dataset", "n_rows", "n_features", "defect_rate", "zeror_accuracy", "pct_exact_dups", "pct_conflicting_rows", "n_nonpos_loc"]
    ].copy()
    t1.columns = ["Dataset", "Rows", "Feats", "Defect Rate", "ZeroR Acc", "Exact Dups (%)", "Conflicts (%)", "LOC<=0"]
    save_table(
        t1,
        "table1_data_quality",
        "Forensic Data-Quality Audit of the Seven NASA/PROMISE Static-Metric Datasets.",
        "tab:data_quality",
    )

    # Table 2: Main 3-Regime Comparative Benchmark (10 seeds)
    order = [
        "CEDR", "ExactGBDT_Density", "HistGBDT_Density", "Unsup_InvLOC", "CBS_Plus",
        "ExactGBDT", "HistGBDT", "RandomForest", "LogisticRegression", "NaiveBayes", "J48_DecisionTree", "ZeroR",
    ]
    t2_rows = []
    for reg, reg_lbl in [
        ("within_project", "Within-Project (NASA, n=7)"),
        ("cross_release", "Cross-Release (OOP, n=20)"),
        ("cross_project_lopo", "Cross-Project LOPO (n=7)"),
    ]:
        sub = manifest[manifest["regime"] == reg]
        g = sub.groupby("model")[["roc_auc", "pr_auc", "mcc", "brier", "ece", "recall_at_20loc", "popt20"]].mean()
        for m in order:
            r = g.loc[m]
            t2_rows.append({
                "Regime": reg_lbl,
                "Model": MODEL_LABELS[m],
                "ROC-AUC": f"{r['roc_auc']:.4f}",
                "PR-AUC": f"{r['pr_auc']:.4f}",
                "MCC": f"{r['mcc']:.4f}",
                "Brier": f"{r['brier']:.4f}",
                "ECE": f"{r['ece']:.4f}",
                "Rec@20%": f"{r['recall_at_20loc']:.4f}",
                "Popt20": f"{r['popt20']:.4f}",
            })
    save_table(
        pd.DataFrame(t2_rows),
        "table2_main_benchmark",
        "10-Seed Comparative Benchmark Across Within-Project, Cross-Release, and Cross-Project LOPO Regimes.",
        "tab:main_benchmark",
    )

    # Table 3: Paired Statistical Summary (CEDR vs Key Baselines on Popt20 & ROC-AUC)
    key_bases = ["RandomForest", "LogisticRegression", "ExactGBDT", "HistGBDT", "CBS_Plus", "HistGBDT_Density", "ExactGBDT_Density", "Unsup_InvLOC"]
    t3_rows = []
    for reg, reg_lbl in [("within_project", "Within-Project (n=7)"), ("cross_release", "Cross-Release (n=20)"), ("cross_project_lopo", "LOPO (n=7)")]:
        for met in ["popt20", "roc_auc"]:
            sub = stats_df[(stats_df["regime"] == reg) & (stats_df["metric"] == met) & (stats_df["baseline"].isin(key_bases))]
            for _, r in sub.iterrows():
                t3_rows.append({
                    "Regime": reg_lbl,
                    "Metric": met.upper(),
                    "Baseline": MODEL_LABELS[r["baseline"]],
                    "Delta": f"{r['delta_favors_cedr']:+.4f}",
                    "Hedges_gz": f"{r['hedges_gz']:+.2f}",
                    "Wilcoxon_p": f"{r['wilcoxon_p']:.4f}" if r["wilcoxon_p"] >= 1e-4 else f"{r['wilcoxon_p']:.2e}",
                    "Holm_p": f"{r['holm_family_w_p']:.4f}" if r["holm_family_w_p"] >= 1e-4 else f"{r['holm_family_w_p']:.2e}",
                    "BH_q": f"{r['bh_fdr_w_q']:.4f}" if r["bh_fdr_w_q"] >= 1e-4 else f"{r['bh_fdr_w_q']:.2e}",
                    "W/L": f"{int(r['wins'])}/{int(r['losses'])}",
                })
    save_table(
        pd.DataFrame(t3_rows),
        "table3_paired_statistics",
        "Task-Level Paired Statistical Comparisons (CEDR vs. Baselines; Exact Two-Sided Wilcoxon, Holm-Bonferroni, and BH-FDR).",
        "tab:paired_stats",
    )

    # Table 4: Ablation Study Summary
    ab_g = ab.groupby(["regime", "variant"])[["roc_auc", "mcc", "brier", "ece", "recall_at_20loc", "popt20"]].mean().reset_index()
    t4_rows = []
    for _, r in ab_g.iterrows():
        t4_rows.append({
            "Regime": "Within-Project" if r["regime"] == "within_project" else "Cross-Release",
            "Variant": r["variant"],
            "ROC-AUC": f"{r['roc_auc']:.4f}",
            "MCC": f"{r['mcc']:.4f}",
            "Brier": f"{r['brier']:.4f}",
            "ECE": f"{r['ece']:.4f}",
            "Rec@20%": f"{r['recall_at_20loc']:.4f}",
            "Popt20": f"{r['popt20']:.4f}",
        })
    save_table(
        pd.DataFrame(t4_rows),
        "table4_ablations",
        "5-Seed Multi-Component Ablation Study of CEDR Across Within-Project and Cross-Release Regimes.",
        "tab:ablations",
    )
    print("Generated 4 programmatic publication tables (.csv, .md, .tex).")


def fig1_leakage_audit(dq: pd.DataFrame, base: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Data-quality contamination in NASA/PROMISE
    nasa = dq[dq["suite"] == "nasa_promise"].sort_values("pct_exact_dups", ascending=True)
    y_pos = np.arange(len(nasa))
    axes[0].barh(y_pos + 0.18, nasa["pct_exact_dups"], height=0.35, color=C_ORANGE, label="Exact duplicates (%)")
    axes[0].barh(y_pos - 0.18, nasa["pct_conflicting_rows"], height=0.35, color=C_PURPLE, label="Conflicting labels (%)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(nasa["dataset"].str.upper())
    axes[0].set_xlabel("Percentage of Raw Rows (%)")
    axes[0].set_title("(a) NASA/PROMISE Data-Quality Contamination")
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    for i, (d, c) in enumerate(zip(nasa["pct_exact_dups"], nasa["pct_conflicting_rows"])):
        axes[0].text(d + 0.7, i + 0.18, f"{d:.1f}%", va="center", fontsize=7.5)
        axes[0].text(c + 0.7, i - 0.18, f"{c:.1f}%", va="center", fontsize=7.5)
    axes[0].set_xlim(0, 50)

    # Panel B: Leaky vs Sanitized MCC across 9 Bobade & Puri classifiers
    piv = base.groupby(["model", "regime"])["mcc"].mean().unstack()
    piv = piv.sort_values("sanitized", ascending=True)
    y2 = np.arange(len(piv))
    axes[1].hlines(y2, piv["sanitized"], piv["uncleaned_leaky"], color=C_GRAY, linewidth=1.8, alpha=0.7)
    axes[1].scatter(piv["uncleaned_leaky"], y2, color=C_ORANGE, s=60, zorder=3, label="Uncleaned + Pre-Split Leaky")
    axes[1].scatter(piv["sanitized"], y2, color=C_BLUE, s=60, zorder=4, label="Shepperd-Cleaned + Sanitized")
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(piv.index)
    axes[1].set_xlabel("Matthews Correlation Coefficient (MCC)")
    axes[1].set_title("(b) Leakage Inflation & Ranking Inversion (9 Classifiers)")
    axes[1].legend(loc="lower right", frameon=True)
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].set_xlim(-0.04, 0.92)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig1_leakage_audit.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_leakage_audit.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_pareto_frontier(manifest: pd.DataFrame) -> None:
    regimes = [
        ("within_project", "(a) Within-Project NASA/PROMISE (n=7)"),
        ("cross_release", "(b) Cross-Release Temporal Shift (n=20)"),
        ("cross_project_lopo", "(c) Cross-Project LOPO Shift (n=7)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    highlight = {
        "CEDR": (C_BLUE, "*", 220, 5),
        "ExactGBDT_Density": (C_GREEN, "D", 65, 4),
        "HistGBDT_Density": (C_SKY, "s", 60, 4),
        "Unsup_InvLOC": (C_ORANGE, "^", 85, 4),
        "CBS_Plus": (C_PURPLE, "P", 70, 3),
        "RandomForest": (C_YELLOW, "o", 55, 3),
        "LogisticRegression": ("#882255", "v", 55, 3),
        "ExactGBDT": (C_GRAY, "o", 45, 2),
        "HistGBDT": ("#999999", "o", 45, 2),
        "NaiveBayes": ("#AA4499", "X", 50, 2),
        "J48_DecisionTree": ("#BBBBBB", "d", 45, 2),
    }

    for ax, (reg, title) in zip(axes, regimes):
        sub = manifest[(manifest["regime"] == reg) & (manifest["model"] != "ZeroR")]
        g = sub.groupby("model")[["roc_auc", "popt20"]].mean()
        for m, (col, mk, sz, zo) in highlight.items():
            if m not in g.index:
                continue
            x, y = g.loc[m, "roc_auc"], g.loc[m, "popt20"]
            ax.scatter(x, y, c=col, marker=mk, s=sz, zorder=zo, edgecolors=C_BLACK, linewidths=0.6, label=MODEL_LABELS[m])

        # Annotate key points cleanly without overlap
        for m, dx, dy in [
            ("CEDR", -0.008, 0.025),
            ("Unsup_InvLOC", 0.012, -0.035),
            ("RandomForest", -0.02, -0.045),
            ("CBS_Plus", 0.010, 0.015),
        ]:
            if m in g.index:
                x, y = g.loc[m, "roc_auc"], g.loc[m, "popt20"]
                ha = "right" if dx < 0 else "left"
                ax.annotate(
                    MODEL_LABELS[m], (x, y), xytext=(x + dx, y + dy),
                    fontsize=7.5, fontweight="bold" if m == "CEDR" else "normal",
                    ha=ha, color=C_BLUE if m == "CEDR" else C_BLACK,
                )

        ax.set_title(title)
        ax.set_xlabel("Discrimination (ROC-AUC)")
        if ax is axes[0]:
            ax.set_ylabel("Effort-Aware QA Efficiency (Popt20)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlim(0.47, 0.86)
        ax.set_ylim(0.0, 0.65)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.10), frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_pareto_frontier.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_pareto_frontier.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_cross_release_heatmap(manifest: pd.DataFrame) -> None:
    cr = manifest[manifest["regime"] == "cross_release"].copy()
    models = ["CEDR", "ExactGBDT_Density", "HistGBDT_Density", "Unsup_InvLOC", "CBS_Plus", "ExactGBDT", "RandomForest", "LogisticRegression"]
    piv = cr[cr["model"].isin(models)].groupby(["task", "model"])["popt20"].mean().unstack()[models]
    piv.columns = [MODEL_LABELS[c] for c in piv.columns]

    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="viridis", vmin=0.0, vmax=0.85)
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=8.0)
    ax.set_title("Per-Release Effort-Aware Popt20 Across 20 Chronological PROMISE-OOP Shifts (10-Seed Mean)")

    arr = piv.to_numpy()
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            txt_col = "white" if val < 0.45 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=7.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Popt20 (higher is better)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cross_release_heatmap.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_cross_release_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_ablations_and_alpha(ab: pd.DataFrame, sens: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Ablation deltas vs CEDR_Full on Popt20
    variants = [
        "CEDR_FixedAlpha1.0",
        "CEDR_NoLogTransform",
        "CEDR_NoCalibration",
        "CEDR_SingleHGB",
        "CEDR_SingleLR",
        "CEDR_FixedThreshold0.5",
        "CEDR_EffortBlind_Alpha0.0",
    ]
    v_labels = [
        "Fixed alpha=1.0",
        "No log1p transform",
        "No calibration",
        "Single HistGBDT",
        "Single L2-LR",
        "Fixed tau=0.5",
        "Effort-blind (alpha=0)",
    ]
    g = ab.groupby(["regime", "variant"])["popt20"].mean()
    d_wp = [g.loc[("within_project", v)] - g.loc[("within_project", "CEDR_Full")] for v in variants]
    d_cr = [g.loc[("cross_release", v)] - g.loc[("cross_release", "CEDR_Full")] for v in variants]

    y = np.arange(len(variants))
    axes[0].barh(y + 0.18, d_wp, height=0.35, color=C_BLUE, label="Within-Project NASA")
    axes[0].barh(y - 0.18, d_cr, height=0.35, color=C_ORANGE, label="Cross-Release OOP")
    axes[0].axvline(0.0, color=C_BLACK, linewidth=1.0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(v_labels)
    axes[0].set_xlabel("Change in Popt20 Relative to CEDR_Full")
    axes[0].set_title("(a) Component Ablation Impact on Popt20")
    axes[0].legend(loc="lower left", frameon=True)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Alpha-sensitivity curve with +-1 SE bands
    for reg, col, lbl in [
        ("within_project", C_BLUE, "Within-Project NASA (n=7)"),
        ("cross_release", C_ORANGE, "Cross-Release OOP (n=20)"),
    ]:
        sub = sens[sens["regime"] == reg]
        grp = sub.groupby("alpha")["popt20"].agg(["mean", "sem"]).reset_index()
        axes[1].plot(grp["alpha"], grp["mean"], marker="o", color=col, linewidth=2.0, label=lbl)
        axes[1].fill_between(grp["alpha"], grp["mean"] - grp["sem"], grp["mean"] + grp["sem"], color=col, alpha=0.18)

    axes[1].axvline(1.0, color=C_GREEN, linestyle="--", linewidth=1.3, label="Exact density (alpha=1.0)")
    axes[1].set_xlabel("Effort-Elasticity Exponent (alpha)")
    axes[1].set_ylabel("Effort-Aware Popt20 (Mean +/- 1 SE)")
    axes[1].set_title("(b) Sensitivity to Effort-Elasticity Exponent alpha")
    axes[1].legend(loc="lower right", frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig4_ablations_and_alpha.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_ablations_and_alpha.pdf", bbox_inches="tight")
    plt.close(fig)


def fig5_efficiency_and_calibration(manifest: pd.DataFrame) -> None:
    wp = manifest[manifest["regime"] == "within_project"]
    g = wp.groupby("model")[["brier", "ece", "model_size_kb", "fit_time_ms"]].mean()
    order = ["CEDR", "ExactGBDT_Density", "HistGBDT_Density", "LogisticRegression", "CBS_Plus", "RandomForest", "J48_DecisionTree", "NaiveBayes"]
    g = g.loc[order]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))
    y = np.arange(len(order))
    labels = [MODEL_LABELS[m] for m in order]

    # Panel A: Calibration (Brier & ECE)
    axes[0].barh(y + 0.18, g["brier"], height=0.34, color=C_BLUE, label="Brier Score (lower better)")
    axes[0].barh(y - 0.18, g["ece"], height=0.34, color=C_SKY, label="ECE (lower better)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("Calibration Error")
    axes[0].set_title("(a) Probability Calibration (Within-Project NASA)")
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Model Memory Footprint (log-scale KB)
    colors = [C_BLUE if m == "CEDR" else C_GRAY for m in order]
    axes[1].barh(y, g["model_size_kb"], color=colors, height=0.55)
    axes[1].set_xscale("log")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels)
    axes[1].set_xlabel("Serialized Model Footprint (KB, log scale)")
    axes[1].set_title("(b) Deployment Memory Footprint (KB)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    for i, val in enumerate(g["model_size_kb"]):
        axes[1].text(val * 1.18, i, f"{val:.1f} KB", va="center", fontsize=7.5)
    axes[1].set_xlim(1.0, 25000.0)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig5_efficiency_and_calibration.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_efficiency_and_calibration.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    dq = pd.read_csv("research/reproduction/data_quality_audit.csv")
    base = pd.read_csv("research/reproduction/baseline_results.csv")
    manifest = pd.read_csv("results/v1_frozen/final_experiment_manifest.csv")
    stats_df = pd.read_csv("results/v1_frozen/statistical_tests.csv")
    ab = pd.read_csv("results/v1_frozen/ablations/ablation_results.csv")
    sens = pd.read_csv("results/v1_frozen/ablations/alpha_sensitivity.csv")

    generate_tables(dq, base, manifest, stats_df, ab)
    fig1_leakage_audit(dq, base)
    fig2_pareto_frontier(manifest)
    fig3_cross_release_heatmap(manifest)
    fig4_ablations_and_alpha(ab, sens)
    fig5_efficiency_and_calibration(manifest)
    print("Generated all 5 300-DPI PNG + PDF publication figures in research/publication/final_figures/.")


if __name__ == "__main__":
    main()
