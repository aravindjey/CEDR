"""Generate publication-quality Overall CEDR System Architecture Diagram (Fig. 1)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG_DIR = Path("research/publication/final_figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#EBF4FA", ec="#00629B", title_col="#004470", lw=1.4, fontsize=8.5):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_col, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=fontsize - 1.3, color="#222222", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_col, zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#333333"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=color, lw=1.3),
        zorder=5,
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Stage containers (subtle dashed IEEE-style grouping boxes)
    containers = [
        (0.01, 0.56, 0.30, 0.40, "1. Data Sanitization & Disjoint Split", "#F7FAFC", "#00629B"),
        (0.34, 0.56, 0.31, 0.40, "2. Strictly In-Fold Preprocessing & OOF", "#F7FAFC", "#00629B"),
        (0.68, 0.56, 0.31, 0.40, "3. Calibration & Effort-Density Tuning", "#F7FAFC", "#00629B"),
        (0.01, 0.04, 0.98, 0.44, "4. Multi-Regime Evaluation, Statistical Audit & QA Prioritization", "#FAFAFA", "#555555"),
    ]
    for cx, cy, cw, ch, label, fc, ec in containers:
        rect = FancyBboxPatch(
            (cx, cy), cw, ch,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor=fc, edgecolor=ec, linewidth=1.1, linestyle="--", zorder=1,
        )
        ax.add_patch(rect)
        ax.text(cx + 0.012, cy + ch - 0.028, label, ha="left", va="top",
                fontsize=8.5, fontweight="bold", color=ec, zorder=2)

    # Row 1: Stage 1
    draw_box(ax, 0.03, 0.76, 0.26, 0.13, "Raw PROMISE Archives", "7 NASA MDP + 27 Multi-Release OOP", fc="#FFF4EC", ec="#D55E00", title_col="#A34400")
    draw_box(ax, 0.03, 0.59, 0.26, 0.13, "Shepperd Cleaning & Split", "Drop conflicts & exact dups; LOC >= 1", fc="#EBF4FA", ec="#00629B")
    arrow(ax, 0.16, 0.76, 0.16, 0.72)

    # Row 1: Stage 2
    draw_box(ax, 0.36, 0.76, 0.27, 0.13, "In-Fold Transform Pipeline", "Median Impute -> SignedLog1p -> Z-Scale", fc="#EBF4FA", ec="#00629B")
    draw_box(ax, 0.36, 0.59, 0.27, 0.13, "5-Fold Inner OOF Base Stack", "HistGBDT + ExactGBDT + L2-LR", fc="#E8F6F1", ec="#009E73", title_col="#00664B")
    arrow(ax, 0.29, 0.655, 0.36, 0.825)
    arrow(ax, 0.495, 0.76, 0.495, 0.72)

    # Row 1: Stage 3
    draw_box(ax, 0.70, 0.76, 0.27, 0.13, "Log-Odds Stack & Calibration", "Non-neg Meta-LR; Platt vs Isotonic (Brier)", fc="#E8F6F1", ec="#009E73", title_col="#00664B")
    draw_box(ax, 0.70, 0.59, 0.27, 0.13, "CEDR Defect-Density Score", "s(x,e) = p_cal(x) / LOC^alpha  &  tau*", fc="#00629B", ec="#004470", title_col="#FFFFFF")
    # Re-render subtitle white on dark blue
    for txt in ax.texts[-1:]:
        txt.set_color("#E6F2FA")
    arrow(ax, 0.63, 0.655, 0.70, 0.825)
    arrow(ax, 0.835, 0.76, 0.835, 0.72)

    # Connector from Stage 3 down to Stage 4
    arrow(ax, 0.835, 0.59, 0.835, 0.45)

    # Row 2: Stage 4 (4 evaluation pillars)
    draw_box(ax, 0.03, 0.25, 0.22, 0.16, "3 Deployment Regimes", "Within-Project (n=7)\nCross-Release (n=20) | LOPO (n=7)", fc="#FFFFFF", ec="#00629B")
    draw_box(ax, 0.27, 0.25, 0.22, 0.16, "11 Fair Baselines", "5 Sanitized Classic + 2 GBDTs\n1/LOC, CBS+, 2 GBDT/LOC", fc="#FFFFFF", ec="#00629B")
    draw_box(ax, 0.51, 0.25, 0.22, 0.16, "Multi-Objective Metrics", "ROC-AUC, PR-AUC, MCC\nBrier, ECE, Rec@20%, Popt20", fc="#FFFFFF", ec="#00629B")
    draw_box(ax, 0.75, 0.25, 0.22, 0.16, "QA Inspection Queue", "Prioritized Modules (20% LOC)\n423.5 KB Footprint | <5 ms CPU", fc="#E8F6F1", ec="#009E73", title_col="#00664B")

    arrow(ax, 0.25, 0.33, 0.27, 0.33)
    arrow(ax, 0.49, 0.33, 0.51, 0.33)
    arrow(ax, 0.73, 0.33, 0.75, 0.33)

    # Bottom verification banner
    draw_box(ax, 0.03, 0.07, 0.94, 0.12,
             "Automated Integrity & Statistical Verification Gate",
             "6/6 pytest Zero-Leakage & Perturbation Tests (atol=1e-12)  |  4,080 Benchmark + 1,080 Ablation Runs (0 Failures)  |  Task-Level Wilcoxon, Holm-Bonferroni & BH-FDR",
             fc="#FFF8E6", ec="#E69F00", title_col="#8A5A00", fontsize=8.3)

    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "fig0_cedr_architecture.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig0_cedr_architecture.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig0_cedr_architecture.png/.pdf")


if __name__ == "__main__":
    main()
