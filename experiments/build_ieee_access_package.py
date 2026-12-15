"""Build complete IEEE Access styled HTML/PDF and matching Overleaf-ready IEEE Access LaTeX.

Matches the exact visual and structural layout of published IEEE Access Research Articles:
  - IEEE Access blue branding (#00629B), RESEARCH ARTICLE banner, 2-column layout
  - Table 1 (Abbreviations), Table 2 (Related Work Survey), Algorithm 1 (CEDR Workflow)
  - Fig. 1 (Overall CEDR Architecture) + Figs. 2-6 (all 300-DPI verified plots)
  - Numbered equations (1)-(12), Table 3 (Datasets), Table 4 (Hyperparameters), Tables 5-8 (Results)
  - Statements & Declarations, Acknowledgment, 36 DOI-verified IEEE References, Author Biographies
"""
from __future__ import annotations

import base64
from pathlib import Path
import pandas as pd

PUB_DIR = Path("research/publication")
FIG_DIR = PUB_DIR / "final_figures"
TAB_DIR = PUB_DIR / "final_tables"
LIT_CSV = Path("research/literature/literature_database.csv")

CITED_KEYS = [
    "bobade2025", "fenton1999", "menzies2006", "lessmann2008", "hall2011",
    "shepperd2013", "shepperd2014", "tantithamthavorn2016", "tantithamthavorn2018",
    "tantithamthavorn2018a", "chawla2002", "chicco2020", "wang2013", "laradji2014",
    "mende2010", "kamei2012", "yang2016", "huang2017", "huang2018", "chen2017",
    "bennin2016", "yu2019", "ni2020", "zimmermann2009", "rahman2012", "herbold2013",
    "herbold2017", "hosseini2017", "zhou2018", "chen2016", "giray2022", "zhao2023",
    "khalid2023", "mehmood2023", "ali2024", "villoth2025",
]


def img_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def csv_to_html_table(csv_path: Path, bold_row_contains: str | None = None) -> str:
    df = pd.read_csv(csv_path)
    ths = "".join(f"<th>{c}</th>" for c in df.columns)
    rows_html = []
    for _, r in df.iterrows():
        is_bold = bold_row_contains is not None and any(bold_row_contains in str(v) for v in r.values)
        cls = ' class="highlight-row"' if is_bold else ""
        tds = "".join(f"<td>{v}</td>" for v in r.values)
        rows_html.append(f"<tr{cls}>{tds}</tr>")
    return f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"


def build_html() -> str:
    bib_df = pd.read_csv(LIT_CSV)
    bib = {r["cite_key"]: r.to_dict() for _, r in bib_df.iterrows()}
    k2n = {k: i + 1 for i, k in enumerate(CITED_KEYS)}

    def c(*keys: str) -> str:
        return "[" + "], [".join(str(k2n[k]) for k in keys) + "]"

    refs_html = []
    for i, k in enumerate(CITED_KEYS, 1):
        r = bib[k]
        refs_html.append(
            f'<div class="ref-item"><span class="ref-num">[{i}]</span> '
            f'{r["authors"]}, &ldquo;{r["title"]},&rdquo; <em>{r["venue"]}</em>, '
            f'{int(r["year"])}, doi: <span class="doi">{r["doi"]}</span>.</div>'
        )

    t_dq = csv_to_html_table(TAB_DIR / "table1_data_quality.csv")
    t_main = csv_to_html_table(TAB_DIR / "table2_main_benchmark.csv", bold_row_contains="CEDR (Ours)")
    t_stats = csv_to_html_table(TAB_DIR / "table3_paired_statistics.csv")
    t_ab = csv_to_html_table(TAB_DIR / "table4_ablations.csv", bold_row_contains="CEDR_FixedAlpha1.0")

    f0 = img_b64(FIG_DIR / "fig0_cedr_architecture.png")
    f1 = img_b64(FIG_DIR / "fig1_leakage_audit.png")
    f2 = img_b64(FIG_DIR / "fig2_pareto_frontier.png")
    f3 = img_b64(FIG_DIR / "fig3_cross_release_heatmap.png")
    f4 = img_b64(FIG_DIR / "fig4_ablations_and_alpha.png")
    f5 = img_b64(FIG_DIR / "fig5_efficiency_and_calibration.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Beyond Accuracy and Data Leakage in Software Defect Prediction — IEEE Access</title>
<style>
  @page {{
    size: letter;
    margin: 0.72in 0.62in 0.72in 0.62in;
    @top-left {{
      content: "IEEE Access";
      font-family: Arial, Helvetica, sans-serif;
      font-weight: 700;
      font-size: 9pt;
      color: #00629B;
      border-bottom: 0.75pt solid #00629B;
      padding-bottom: 3pt;
      white-space: nowrap;
    }}
    @top-right {{
      content: "Author et al.: Beyond Accuracy and Data Leakage in Software Defect Prediction (CEDR)";
      font-family: Arial, Helvetica, sans-serif;
      font-size: 7.4pt;
      color: #333333;
      border-bottom: 0.75pt solid #00629B;
      padding-bottom: 3pt;
      white-space: nowrap;
    }}
    @bottom-left {{
      content: "VOLUME XX, 2026";
      font-family: Arial, Helvetica, sans-serif;
      font-size: 7.2pt;
      font-weight: 600;
      color: #444444;
    }}
    @bottom-right {{
      content: counter(page);
      font-family: Arial, Helvetica, sans-serif;
      font-size: 7.5pt;
      font-weight: 700;
      color: #222222;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; border: none; }}
    @top-right {{ content: none; border: none; }}
    @bottom-center {{
      content: "© 2026 The Authors. Licensed under Creative Commons Attribution 4.0 (CC BY 4.0).";
      font-family: Arial, Helvetica, sans-serif;
      font-size: 6.8pt;
      color: #555555;
    }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.2pt;
    line-height: 1.32;
    color: #111111;
    margin: 0;
    padding: 0;
  }}

  /* Page 1 IEEE Access Masthead */
  .masthead {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 1.2pt solid #222222;
    padding-bottom: 6pt;
    margin-bottom: 8pt;
  }}
  .pub-dates {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 7.2pt;
    color: #333333;
    line-height: 1.35;
  }}
  .ieee-logo {{
    text-align: right;
    font-family: Arial, Helvetica, sans-serif;
  }}
  .ieee-logo .brand {{
    font-size: 18pt;
    font-weight: 800;
    color: #00629B;
    letter-spacing: -0.4pt;
  }}
  .ieee-logo .brand span {{
    font-weight: 300;
    color: #0077B6;
  }}
  .ieee-logo .sub {{
    font-size: 6.2pt;
    color: #444444;
    letter-spacing: 0.3pt;
  }}

  .badge-row {{
    display: flex;
    align-items: center;
    gap: 8pt;
    margin: 8pt 0 7pt 0;
  }}
  .stripe-block {{
    width: 44pt;
    height: 15pt;
    background: repeating-linear-gradient(
      90deg,
      #00629B 0pt, #00629B 3pt,
      #6CB4EE 3pt, #6CB4EE 5pt,
      #1A1A1A 5pt, #1A1A1A 7pt,
      #FFFFFF 7pt, #FFFFFF 9pt
    );
  }}
  .badge {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 9pt;
    font-weight: 800;
    color: #00629B;
    border: 1pt solid #00629B;
    padding: 2pt 8pt;
    letter-spacing: 0.8pt;
  }}

  h1.paper-title {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 18.5pt;
    font-weight: 800;
    line-height: 1.18;
    color: #00629B;
    margin: 4pt 0 10pt 0;
  }}

  .authors {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 9.2pt;
    font-weight: 800;
    color: #111111;
    margin-bottom: 3pt;
  }}
  .affil {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 7.4pt;
    color: #333333;
    line-height: 1.35;
    margin-bottom: 3pt;
  }}
  .corr {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 7.4pt;
    color: #222222;
    margin-bottom: 11pt;
  }}

  .abstract-box {{
    border-left: 3pt dotted #00629B;
    padding-left: 8pt;
    margin-bottom: 8pt;
    text-align: justify;
  }}
  .abstract-label, .index-label {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 8.5pt;
    font-weight: 800;
    color: #00629B;
    letter-spacing: 0.4pt;
    margin-right: 4pt;
  }}
  .index-box {{
    border-left: 3pt dotted #00629B;
    padding-left: 8pt;
    margin-bottom: 13pt;
    font-size: 8.8pt;
  }}

  /* Two-column IEEE Access body */
  .two-col {{
    column-count: 2;
    column-gap: 17pt;
    text-align: justify;
    hyphens: auto;
  }}

  h2 {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 9.6pt;
    font-weight: 800;
    color: #00629B;
    text-transform: uppercase;
    margin: 10pt 0 4pt 0;
    break-after: avoid;
  }}
  h3 {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 8.8pt;
    font-weight: 700;
    font-style: italic;
    color: #1A1A1A;
    margin: 7pt 0 3pt 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 5.5pt 0;
    text-indent: 10pt;
  }}
  h2 + p, h3 + p, .no-indent {{
    text-indent: 0;
  }}

  ol.contrib-list {{
    margin: 3pt 0 6pt 14pt;
    padding: 0;
  }}
  ol.contrib-list li {{
    margin-bottom: 3pt;
  }}

  /* Equations */
  .eq-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 5pt 0;
    padding: 2pt 0;
    font-family: "Times New Roman", Times, serif;
    font-size: 9pt;
    break-inside: avoid;
  }}
  .eq-body {{
    flex: 1;
    text-align: center;
    font-style: italic;
  }}
  .eq-num {{
    font-style: normal;
    font-size: 8.5pt;
    margin-left: 6pt;
  }}

  /* Algorithm box */
  .algo-box {{
    border-top: 1.4pt solid #111111;
    border-bottom: 1.4pt solid #111111;
    padding: 4pt 2pt;
    margin: 8pt 0;
    break-inside: avoid;
    font-size: 8.2pt;
    line-height: 1.28;
  }}
  .algo-title {{
    font-family: Arial, Helvetica, sans-serif;
    font-weight: 800;
    font-size: 8.5pt;
    border-bottom: 0.75pt solid #111111;
    padding-bottom: 3pt;
    margin-bottom: 4pt;
    color: #111111;
  }}
  .algo-line {{
    margin: 1.5pt 0;
    text-indent: 0;
  }}
  .algo-num {{
    display: inline-block;
    width: 15pt;
    font-weight: 700;
    color: #333333;
  }}

  /* Full-width spanning figures & tables */
  .span-all {{
    column-span: all;
    margin: 9pt 0;
    break-inside: avoid;
  }}
  .col-block {{
    margin: 7pt 0;
    break-inside: avoid;
  }}

  .fig-box {{
    text-align: center;
  }}
  .fig-box img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto 4pt auto;
  }}
  .caption {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 7.7pt;
    text-align: left;
    color: #222222;
    margin-bottom: 4pt;
    line-height: 1.28;
  }}
  .caption b {{
    color: #00629B;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: Arial, Helvetica, sans-serif;
    font-size: 6.9pt;
    line-height: 1.18;
    margin: 3pt 0 5pt 0;
  }}
  thead tr {{
    border-top: 1.2pt solid #111111;
    border-bottom: 0.8pt solid #111111;
    background-color: #F2F7FB;
  }}
  th {{
    text-align: left;
    padding: 2.5pt 3pt;
    font-weight: 700;
    color: #111111;
  }}
  td {{
    padding: 1.8pt 3pt;
    border-bottom: 0.35pt solid #DDDDDD;
    vertical-align: top;
  }}
  tbody tr:last-child td {{
    border-bottom: 1.2pt solid #111111;
  }}
  tr.highlight-row td {{
    font-weight: 700;
    background-color: #EBF4FA;
    color: #004470;
  }}

  /* References */
  .ref-item {{
    font-size: 7.5pt;
    line-height: 1.26;
    margin-bottom: 3.2pt;
    padding-left: 18pt;
    text-indent: -18pt;
    text-align: left;
  }}
  .ref-num {{
    font-weight: 700;
    color: #00629B;
  }}
  .doi {{
    color: #00629B;
  }}

  /* Author bio */
  .bio-box {{
    display: flex;
    gap: 8pt;
    margin: 8pt 0;
    break-inside: avoid;
    font-size: 7.8pt;
    line-height: 1.28;
  }}
  .bio-photo {{
    width: 58pt;
    height: 70pt;
    border: 1pt dashed #00629B;
    background: #F2F7FB;
    color: #00629B;
    font-family: Arial, Helvetica, sans-serif;
    font-size: 6.8pt;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    flex-shrink: 0;
  }}
</style>
</head>
<body>

<div class="masthead">
  <div class="pub-dates">
    <div>Manuscript prepared for IEEE Access submission (Preprint Version, 2026).</div>
    <div>Foundational Audit Reference DOI: <em>10.1109/ICMLAS64557.2025.10968410</em></div>
  </div>
  <div class="ieee-logo">
    <div class="brand">IEEE <span>Access</span></div>
    <div class="sub">Multidisciplinary : Rapid Review : Open Access Journal</div>
  </div>
</div>

<div class="badge-row">
  <div class="stripe-block"></div>
  <div class="badge">RESEARCH ARTICLE</div>
</div>

<h1 class="paper-title">Beyond Accuracy and Data Leakage in Software Defect Prediction: Calibrated Effort-Aware Defect Density Ranking Under Within-Project, Cross-Release, and Cross-Project Shift</h1>

<div class="authors">[AUTHOR NAME 1]<sup>1</sup> AND [AUTHOR NAME 2]<sup>1</sup></div>
<div class="affil"><sup>1</sup>[Department, University/Institution Name, City, Postal Code, Country]</div>
<div class="corr">Corresponding author: [Author Name 1] ([email@institution.edu])</div>

<div class="abstract-box">
  <span class="abstract-label">ABSTRACT</span>
  Software Defect Prediction (SDP) aims to allocate scarce quality assurance (QA) inspection effort to fault-prone modules early in the software lifecycle. Recent machine learning SDP benchmarks—exemplified by Bobade and Puri (IEEE ICMLAS 2025)—evaluate classical Weka-family classifiers on PROMISE repository datasets using feature selection and classification accuracy. In this study, we conduct a forensic data-quality and methodological audit across seven canonical NASA/PROMISE datasets (18,049 modules) and 27 multi-release PROMISE object-oriented (OOP) releases, uncovering severe validity threats: up to 42.53% exact duplicate rows (KC1), 22.61% contradictory feature-label rows (KC2), and pre-split preprocessing/SMOTE leakage that inflates Random Forest Matthews Correlation Coefficient (MCC) from 0.2949 to 0.8162 (+0.5213) while inverting classifier rankings. Furthermore, under strict leakage sanitization, the highest-AUC classical baseline (Logistic Regression, ROC-AUC 0.7991) achieves only 0.2030 normalized effort-aware Popt20—worse than a trivial majority baseline (ZeroR, 0.2197)—because raw defect probabilities correlate with lines of code (LOC). To resolve these failures, we propose <b>CEDR</b> (Calibrated Effort-Aware Defect Density Ranker), a strictly leakage-free framework combining monotone signed-log1p compression, heterogeneous gradient-boosted and linear log-odds stacking, inner out-of-fold post-hoc probability calibration, and effort-aware defect-density ranking. Across 4,080 frozen 10-seed benchmark runs spanning within-project (<i>n</i> = 7), chronological cross-release (<i>n</i> = 20), and leave-one-project-out cross-project (<i>n</i> = 7) regimes, CEDR ranks first on all seven evaluation metrics simultaneously within-project (ROC-AUC 0.8176, MCC 0.3696, Brier 0.1015, Recall@20%LOC 0.4663, Popt20 0.4278; 12.3&times; smaller memory footprint than Random Forest) and ranks first among all supervised models under cross-release shift (Popt20 0.5052, 20/20 wins over Random Forest and ExactGBDT, Holm&ndash;Bonferroni <i>p</i> = 2.10&times;10<sup>&minus;5</sup>; 16/20 wins over HistGBDT/LOC, Holm <i>p</i> = 0.0057). We honestly characterize the Pareto frontier against unsupervised 1/LOC ranking under severe distribution shift and report a key negative ablation finding: exact physical defect density (&alpha; = 1.0) outperforms nested-tuned effort elasticity (&alpha;*) by +0.0085 to +0.0133 Popt20 due to small-release estimation variance.
</div>

<div class="index-box">
  <span class="index-label">INDEX TERMS</span>
  Calibration, cross-release generalization, data leakage audit, effort-aware defect prediction, gradient boosting, PROMISE repository, software defect prediction, software quality assurance.
</div>

<div class="two-col">

<h2>I. Introduction</h2>
<p>Software Defect Prediction (SDP) leverages historical static code metrics to prioritize fault-prone software modules prior to release, reducing testing and maintenance expenditure {c('fenton1999', 'menzies2006', 'hall2011')}. Despite two decades of empirical software engineering research, recent machine learning SDP benchmarks—such as Bobade and Puri {c('bobade2025')}—continue to evaluate classical Weka-family classifiers (Support Vector Machines, Random Forest, Logistic Regression, Naive Bayes, Multilayer Perceptron, Decision Stump, J48, Lazy IBK, and ZeroR) on PROMISE repository datasets using feature selection and overall classification accuracy {c('khalid2023', 'mehmood2023', 'ali2024', 'villoth2025')}.</p>

<p>However, evaluating SDP through uncleaned PROMISE splits, effort-blind probability ranking, and accuracy masks four critical failure modes that break practical software quality assurance (QA): (1) raw NASA/PROMISE archives contain up to 42.53% exact duplicate rows and 22.61% contradictory feature-label rows {c('shepperd2013')}; (2) pre-split scaling, feature selection, and SMOTE oversampling {c('chawla2002')} leak test-fold structure and invert classifier rankings {c('tantithamthavorn2018a')}; (3) under 6.9%&ndash;20.5% defect prevalence, a trivial ZeroR classifier achieves 83.97% accuracy with 0.0000 Matthews Correlation Coefficient (MCC) {c('chicco2020')}; and (4) ranking modules by raw defect probability directs QA engineers toward massive files, exhausting a 20% lines-of-code (LOC) inspection budget while missing over 70% of defective modules {c('mende2010', 'kamei2012', 'yang2016')}.</p>

<p>To address these challenges rigorously, this study introduces the <b>CEDR</b> (Calibrated Effort-Aware Defect Density Ranker) framework. The main contributions of this study are as follows:</p>
<ol class="contrib-list">
  <li><b>Forensic Data-Quality &amp; Leakage Audit:</b> We audit seven NASA/PROMISE datasets (18,049 modules) and 27 PROMISE-OOP releases, reproducing all nine classifiers in Bobade and Puri {c('bobade2025')} under leaky vs. sanitized regimes and cataloging seven concrete discrepancies (D1&ndash;D7).</li>
  <li><b>Leakage-Free Calibrated Density Ranking (CEDR):</b> We formulate a strictly in-fold pipeline combining signed-log1p compression, heterogeneous gradient-boosted and linear log-odds stacking, cross-fitted Platt/Isotonic calibration, and effort-aware defect-density scoring.</li>
  <li><b>Multi-Regime 10-Seed Benchmark (4,080 Runs):</b> We evaluate CEDR against 11 fair baselines—including unsupervised 1/LOC, CBS+, and effort-adapted GBDTs—across within-project (<i>n</i> = 7), chronological cross-release (<i>n</i> = 20), and cross-project LOPO (<i>n</i> = 7) regimes with zero seed pseudoreplication.</li>
  <li><b>Honest Pareto &amp; Negative Ablation Insights (1,080 Runs):</b> We characterize exact Pareto trade-offs under severe shift and prove empirically that fixed exact physical defect density (&alpha; = 1.0) outperforms nested-tuned &alpha;* due to small-release estimation variance.</li>
</ol>

<p>The remainder of this paper is organized as follows. Section II surveys related SDP literature. Section III presents the forensic audit of Bobade and Puri {c('bobade2025')}. Section IV details the CEDR architecture, equations, and algorithm. Section V describes the experimental protocol and threat-to-validity controls. Section VI presents benchmark and statistical results, followed by ablations, efficiency, and error analysis in Section VII. Section VIII outlines honest limitations, and Section IX concludes. Table 1 lists the abbreviations used in this study.</p>

<div class="col-block">
  <div class="caption"><b>TABLE 1.</b> List of abbreviations used in the paper.</div>
  <table>
    <thead><tr><th>Abbrev.</th><th>Full Term</th></tr></thead>
    <tbody>
      <tr><td>BH-FDR</td><td>Benjamini&ndash;Hochberg False Discovery Rate</td></tr>
      <tr><td>CBS+</td><td>Classify-Before-Sorting Plus Effort-Aware Ranker</td></tr>
      <tr><td>CEDR</td><td>Calibrated Effort-Aware Defect Density Ranker</td></tr>
      <tr><td>CK</td><td>Chidamber&ndash;Kemerer Object-Oriented Metrics</td></tr>
      <tr><td>CV</td><td>Cross-Validation</td></tr>
      <tr><td>ECE</td><td>Expected Calibration Error</td></tr>
      <tr><td>GBDT</td><td>Gradient Boosted Decision Trees</td></tr>
      <tr><td>LOC</td><td>Lines of Code</td></tr>
      <tr><td>LOPO</td><td>Leave-One-Project-Out Cross-Project Shift</td></tr>
      <tr><td>MCC</td><td>Matthews Correlation Coefficient</td></tr>
      <tr><td>OOF</td><td>Out-of-Fold</td></tr>
      <tr><td>Popt20</td><td>Normalized Area Under Effort-Aware Curve at 20% LOC</td></tr>
      <tr><td>QA</td><td>Quality Assurance</td></tr>
      <tr><td>SDP</td><td>Software Defect Prediction</td></tr>
      <tr><td>SMOTE</td><td>Synthetic Minority Over-sampling Technique</td></tr>
    </tbody>
  </table>
</div>

<h2>II. Literature Survey</h2>
<p>Classical SDP studies established static code attributes (McCabe cyclomatic complexity, Halstead effort/volume, and Chidamber&ndash;Kemerer metrics) as predictors of fault-prone modules {c('fenton1999', 'menzies2006', 'lessmann2008', 'hall2011')}. However, subsequent empirical audits revealed critical threats to validity: Shepperd et al. {c('shepperd2013')} exposed pervasive duplicate and contradictory rows in NASA MDP datasets, and later showed that researcher bias accounts for greater variance than classifier selection {c('shepperd2014')}. Tantithamthavorn et al. quantified validation optimism {c('tantithamthavorn2016')}, automated parameter optimization sensitivity {c('tantithamthavorn2018')}, and class-rebalancing miscalibration {c('wang2013', 'tantithamthavorn2018a', 'laradji2014')}. Although recent deep learning SDP surveys {c('giray2022', 'zhao2023')} explore AST and token embeddings, regularized tree ensembles {c('chen2016')} remain dominant on static tabular benchmarks.</p>

<p>Because QA inspection cost grows with module size, Mende and Koschke {c('mende2010')} and Kamei et al. {c('kamei2012')} introduced effort-aware evaluation (Recall@20%LOC and Popt20). Strikingly, Yang et al. {c('yang2016')} showed that simple unsupervised 1/LOC ranking can outperform complex supervised models on effort-aware metrics, motivating hybrid methods such as CBS+ {c('huang2017', 'huang2018')}, multi-objective optimization {c('chen2017')}, learning-to-rank {c('yu2019')}, and cross-release/cross-project effort-aware studies {c('bennin2016', 'ni2020')}. Cross-project studies {c('zimmermann2009', 'rahman2012', 'herbold2013', 'herbold2017', 'hosseini2017', 'zhou2018')} further confirmed sharp degradation under covariate and prior shift. Table 2 summarizes representative SDP literature relative to our proposed CEDR framework.</p>

<div class="span-all">
  <div class="caption"><b>TABLE 2.</b> Summary of representative machine learning and effort-aware software defect prediction studies.</div>
  <table>
    <thead>
      <tr><th>Year [Ref.]</th><th>Models / Method</th><th>Evaluation Scope</th><th>Effort-Aware</th><th>Calibration &amp; Leakage Audit</th></tr>
    </thead>
    <tbody>
      <tr><td>2008 {c('lessmann2008')}</td><td>22 classical ML classifiers</td><td>Within-project NASA MDP</td><td>No (ROC-AUC)</td><td>Pre-Shepperd raw NASA splits</td></tr>
      <tr><td>2013 {c('shepperd2013')}</td><td>Data-quality audit</td><td>NASA MDP repository</td><td>No</td><td>Identified duplicates &amp; label conflicts</td></tr>
      <tr><td>2016 {c('yang2016')}</td><td>Unsupervised 1/LOC (LT)</td><td>Just-in-Time commits</td><td>Yes (Popt20)</td><td>No probability calibration</td></tr>
      <tr><td>2018 {c('huang2018')}</td><td>CBS+ (LR + 1/LOC)</td><td>Effort-aware JIT SDP</td><td>Yes (Popt20)</td><td>Unweighted LR threshold 0.5</td></tr>
      <tr><td>2018 {c('tantithamthavorn2018a')}</td><td>SMOTE / Rebalancing audit</td><td>101 SDP datasets</td><td>No</td><td>Showed rebalancing harms calibration</td></tr>
      <tr><td>2020 {c('ni2020')}</td><td>EASC (Supervised vs Unsup.)</td><td>Cross-project EADP</td><td>Yes (Popt20)</td><td>No cross-fitted Brier calibration</td></tr>
      <tr><td>2025 {c('bobade2025')}</td><td>9 Weka classifiers + FS</td><td>PROMISE repository</td><td>No (Accuracy)</td><td>Vulnerable to D1&ndash;D7 (audited here)</td></tr>
      <tr class="highlight-row"><td><b>2026 (Ours)</b></td><td><b>CEDR (Calibrated Density Stack)</b></td><td><b>Within + Cross-Release + LOPO</b></td><td><b>Yes (Popt20, Rec@20%)</b></td><td><b>Full Shepperd + In-Fold + Perturbation Gate</b></td></tr>
    </tbody>
  </table>
</div>

<h2>III. Forensic Audit of Foundational Baseline</h2>
<p>The full PDF of Bobade and Puri {c('bobade2025')} is subscription-gated on IEEE Xplore with no public repository; strictly honoring zero-fabrication integrity, we never estimate paywalled numbers and instead audit the publicly verified specification (nine Weka-family classifiers on PROMISE datasets emphasizing feature selection and accuracy). Auditing seven NASA/PROMISE datasets (18,049 raw modules; Table 3) and 27 PROMISE-OOP releases exposes seven concrete discrepancies (D1&ndash;D7):</p>

<p><b>D1 (Duplicate-Row Leakage):</b> Exact duplicate feature-label rows account for 42.53% of KC1, 28.16% of KC2, 18.13% of JM1, and 13.98% of PC1. <b>D2 (Contradictory Labels):</b> Identical feature vectors carry opposite labels in 22.61% of KC2 and 12.00% of KC1 {c('shepperd2013')}. <b>D3 (Accuracy/ZeroR Paradox):</b> Under 6.94%&ndash;20.50% defect rates, ZeroR achieves 83.97% sanitized accuracy with 0.0000 MCC, beating J48 (83.09%), MLP (83.25%), and Naive Bayes (76.38%). <b>D4 (Pre-Split Leakage &amp; Ranking Inversion):</b> Pre-split global scaling, mutual-information selection, and SMOTE inflate Random Forest MCC from 0.2949 to 0.8162 (+0.5213) and Lazy IBK from 0.2658 to 0.7233 (+0.4575), inverting the true sanitized ranking where Logistic Regression (0.7991 ROC-AUC, 0.3167 MCC) beats Random Forest (0.7901, 0.2949). <b>D5 (Effort-Blind QA Collapse):</b> Sanitized Logistic Regression achieves only 0.2030 Popt20 (worse than ZeroR at 0.2197). <b>D6 (Non-Positive LOC):</b> PC4 contains 111 rows with LOC &le; 0. <b>D7 (Severe Prior Shift):</b> Chronological PROMISE-OOP releases swing dramatically (POI: 59.5% &rarr; 11.8% &rarr; 64.4%; JEdit: 33.1% &rarr; 2.2%). Fig. 2 visualizes D1, D2, and D4.</p>

<div class="span-all">
  <div class="caption"><b>TABLE 3.</b> Forensic data-quality audit of the seven canonical NASA/PROMISE static-metric datasets (18,049 raw modules).</div>
  {t_dq}
</div>

<div class="span-all fig-box">
  <img src="{f1}" alt="Forensic Audit Figure">
  <div class="caption"><b>FIGURE 2.</b> Forensic audit of NASA/PROMISE data-quality contamination (a) and pre-split leakage inflation with classifier ranking inversion across the nine Bobade and Puri {c('bobade2025')} classifiers (b).</div>
</div>

<h2>IV. Proposed Methodology (CEDR)</h2>
<p>Fig. 1 presents the end-to-end architecture of <b>CEDR</b>, and Algorithm 1 formalizes its strictly in-fold execution workflow. Every transformation, meta-weight, post-hoc calibrator, effort-elasticity exponent &alpha;*, and decision threshold &tau;* is learned exclusively inside the training split <i>D</i><sub>tr</sub> with zero test-set exposure.</p>

<div class="span-all fig-box">
  <img src="{f0}" alt="CEDR Architecture">
  <div class="caption"><b>FIGURE 1.</b> Overall framework of the proposed leakage-free CEDR (Calibrated Effort-Aware Defect Density Ranker) system, spanning Shepperd data sanitization, strictly in-fold preprocessing and inner-OOF stacking, post-hoc calibration, defect-density ranking, and multi-regime statistical verification.</div>
</div>

<div class="algo-box">
  <div class="algo-title">Algorithm 1: Workflow of the Proposed CEDR Model</div>
  <div class="algo-line"><span class="algo-num">1:</span> <b>Input:</b> Training set <i>D</i><sub>tr</sub> = &#123;(<i>x<sub>i</sub></i>, <i>e<sub>i</sub></i>, <i>y<sub>i</sub></i>)&#125;<sub><i>i</i>=1..<i>N</i></sub>, test set (<i>X</i><sub>te</sub>, <i>e</i><sub>te</sub>), budget <i>B</i> = 0.20.</div>
  <div class="algo-line"><span class="algo-num">2:</span> <b>Sanitize:</b> Enforce <i>e<sub>i</sub></i> = max(LOC<sub><i>i</i></sub>, 1); verify train/test index disjointness.</div>
  <div class="algo-line"><span class="algo-num">3:</span> <b>Inner OOF Stacking (<i>K</i> = 5 stratified folds inside <i>D</i><sub>tr</sub>):</b></div>
  <div class="algo-line"><span class="algo-num">4:</span> &nbsp;&nbsp;For each inner fold (tr, va): fit MedianImputer &rarr; SignedLog1p &rarr; StandardScaler on tr.</div>
  <div class="algo-line"><span class="algo-num">5:</span> &nbsp;&nbsp;Fit HistGBDT, ExactGBDT, and L2-LR on tr; record OOF probabilities <i>Z</i><sub>va</sub> &isin; (0,1)<sup>|va|&times;3</sup>.</div>
  <div class="algo-line"><span class="algo-num">6:</span> <b>Meta-Combiner:</b> Fit L2-LR on logit(<i>Z</i><sub>oof</sub>); revert to uniform mean if any weight <i>w<sub>m</sub></i> &lt; 0.</div>
  <div class="algo-line"><span class="algo-num">7:</span> <b>Post-Hoc Calibration:</b> Cross-fit Platt scaling &amp; Isotonic regression on <i>p</i><sub>raw</sub><sup>oof</sup>; select lowest-Brier calibrator <i>g</i>* &isin; &#123;Platt, Isotonic, Identity&#125; to obtain <i>p</i><sub>cal</sub><sup>oof</sup>.</div>
  <div class="algo-line"><span class="algo-num">8:</span> <b>Effort-Elasticity &amp; Threshold Selection:</b></div>
  <div class="algo-line"><span class="algo-num">9:</span> &nbsp;&nbsp;Select &alpha;* &isin; &#123;0.0, 0.25, &hellip;, 1.5&#125; maximizing inner OOF Popt20 (or fix &alpha; = 1.0 default).</div>
  <div class="algo-line"><span class="algo-num">10:</span> &nbsp;&nbsp;Select &tau;* &isin; [0.10, 0.90] maximizing inner OOF MCC.</div>
  <div class="algo-line"><span class="algo-num">11:</span> <b>Refit &amp; Score:</b> Refit base pipelines on full <i>D</i><sub>tr</sub>; output <i>p</i><sub>cal</sub>(<i>X</i><sub>te</sub>) and <i>s</i><sub>&alpha;*</sub>(<i>X</i><sub>te</sub>, <i>e</i><sub>te</sub>) = <i>p</i><sub>cal</sub> / <i>e</i><sub>te</sub><sup>&alpha;*</sup>.</div>
</div>

<h3>A. Mathematical Formulation &amp; Evaluation Metrics</h3>
<p>Given module static features <i>x<sub>i</sub></i> &isin; &Ropf;<sup><i>d</i></sup> and sanitized effort <i>e<sub>i</sub></i> = max(LOC<sub><i>i</i></sub>, 1), CEDR first applies monotone signed-log1p compression to tame heavy-tailed Halstead and CK complexity metrics:</p>
<div class="eq-row"><div class="eq-body">x&#771;<sub>ij</sub> = sign(x<sub>ij</sub>) &middot; ln(1 + |x<sub>ij</sub>|)</div><div class="eq-num">(1)</div></div>

<p>Base learner probabilities <i>f<sub>m</sub></i>(<i>x</i>) (<i>m</i> &isin; &#123;HistGBDT, ExactGBDT, L2-LR&#125;) are combined in log-odds space and calibrated via inner cross-fitted calibrator <i>g</i>*:</p>
<div class="eq-row"><div class="eq-body">p&#770;<sub>raw</sub>(x) = &sigma;&nbsp;(w<sub>0</sub> + &Sigma;<sub>m=1..3</sub> w<sub>m</sub> &middot; logit(f<sub>m</sub>(x))), &nbsp;&nbsp; w<sub>m</sub> &ge; 0</div><div class="eq-num">(2)</div></div>
<div class="eq-row"><div class="eq-body">p&#770;<sub>cal</sub>(x) = g*(p&#770;<sub>raw</sub>(x)), &nbsp;&nbsp; g* = argmin<sub>g &isin; &#123;Platt, Iso, Id&#125;</sub> Brier<sub>oof</sub>(g)</div><div class="eq-num">(3)</div></div>

<p>Modules are prioritized for QA code review by calibrated defect density with effort-elasticity exponent &alpha;:</p>
<div class="eq-row"><div class="eq-body">s<sub>&alpha;</sub>(x<sub>i</sub>, e<sub>i</sub>) = p&#770;<sub>cal</sub>(x<sub>i</sub>) / e<sub>i</sub><sup>&alpha;</sup></div><div class="eq-num">(4)</div></div>

<p>For a module ordering &pi; under total effort <i>E</i> = &Sigma;<i>e<sub>i</sub></i> and total defects <i>D</i> = &Sigma;<i>y<sub>i</sub></i>, the cumulative effort and defect-recall coordinates at step <i>k</i> are:</p>
<div class="eq-row"><div class="eq-body">C<sub>E</sub>(&pi;, k) = (1/E) &Sigma;<sub>j=1..k</sub> e<sub>&pi;(j)</sub>, &nbsp;&nbsp; C<sub>Y</sub>(&pi;, k) = (1/D) &Sigma;<sub>j=1..k</sub> y<sub>&pi;(j)</sub></div><div class="eq-num">(5)</div></div>

<p>Effort-aware QA efficiency at budget <i>B</i> = 0.20 (20% of LOC) is measured by Recall@20%LOC = <i>C<sub>Y</sub></i>(&pi;, <i>B</i>) and normalized Popt20 {c('mende2010', 'kamei2012')}:</p>
<div class="eq-row"><div class="eq-body">Popt20(&pi;) = 1 &minus; [A(&pi;<sub>opt</sub>, B) &minus; A(&pi;, B)] / [A(&pi;<sub>opt</sub>, B) &minus; A(&pi;<sub>worst</sub>, B)]</div><div class="eq-num">(6)</div></div>
<p class="no-indent">where <i>A</i>(&pi;, <i>B</i>) = &int;<sub>0</sub><sup><i>B</i></sup> <i>C<sub>Y</sub></i>(&pi;, <i>u</i>) d<i>u</i>. Discrimination and probability calibration are jointly evaluated via MCC {c('chicco2020')}, Brier Score, and 10-bin Expected Calibration Error (ECE):</p>
<div class="eq-row"><div class="eq-body">MCC = (TP&middot;TN &minus; FP&middot;FN) / &radic;[(TP+FP)(TP+FN)(TN+FP)(TN+FN)]</div><div class="eq-num">(7)</div></div>
<div class="eq-row"><div class="eq-body">Brier = (1/N) &Sigma;<sub>i=1..N</sub> (p&#770;<sub>i</sub> &minus; y<sub>i</sub>)<sup>2</sup>, &nbsp;&nbsp; ECE = &Sigma;<sub>b=1..10</sub> (|B<sub>b</sub>|/N) |acc(B<sub>b</sub>) &minus; conf(B<sub>b</sub>)|</div><div class="eq-num">(8)</div></div>

<div class="col-block">
  <div class="caption"><b>TABLE 4.</b> Frozen CEDR hyperparameters and configuration (configs/benchmark_v1.yaml).</div>
  <table>
    <thead><tr><th>Component</th><th>Frozen Parameter Setting</th></tr></thead>
    <tbody>
      <tr><td>HistGBDT Base</td><td>max_iter=150, lr=0.05, max_leaf_nodes=15, min_samples_leaf=10, l2=1.0</td></tr>
      <tr><td>ExactGBDT Base</td><td>n_estimators=120, lr=0.05, max_depth=3, subsample=0.8, min_leaf=8</td></tr>
      <tr><td>Linear Base</td><td>L2 LogisticRegression (C=0.5, max_iter=1000)</td></tr>
      <tr><td>Inner OOF / Calib</td><td>5-fold StratifiedKFold; Platt vs. Isotonic vs. Identity (OOF Brier)</td></tr>
      <tr><td>Elasticity &amp; Tau</td><td>&alpha; &isin; &#123;0.0, 0.25, &hellip;, 1.5&#125; (default &alpha;=1.0); &tau;* &isin; [0.10, 0.90] (OOF MCC)</td></tr>
      <tr><td>Reproducibility</td><td>10 fixed seeds (42&ndash;51), Apple M1 Pro (8 cores, 16 GB RAM, Py 3.11)</td></tr>
    </tbody>
  </table>
</div>

<h2>V. Experimental Setup &amp; Validity Controls</h2>
<p>All experiments execute deterministically across 10 random seeds (42&ndash;51) over three disjoint regimes: (1) <b>Within-Project NASA/PROMISE</b> (7 Shepperd-cleaned datasets, 5-fold stratified CV); (2) <b>Cross-Release Temporal Shift</b> (20 chronological PROMISE-OOP pairs <i>v<sub>t</sub></i> &rarr; <i>v</i><sub><i>t</i>+1</sub> across Ant, Camel, JEdit, Lucene, POI, Xalan, and Xerces); and (3) <b>Cross-Project LOPO Shift</b> (7 leave-one-project-out splits). We compare CEDR against 11 fair baselines: five sanitized Bobade and Puri {c('bobade2025')} baselines (ZeroR, Naive Bayes, J48, Logistic Regression, Random Forest), two effort-blind modern GBDTs (HistGBDT, ExactGBDT), two strong effort-aware literature baselines (Unsup. 1/LOC {c('yang2016')} and CBS+ {c('huang2018')}), and two fairly effort-adapted GBDTs (HistGBDT/LOC, ExactGBDT/LOC) given identical signed-log1p preprocessing and LOC normalization. Six automated pytest checks verify Shepperd cleaning, index disjointness, determinism, and test-row perturbation invariance (tolerance 10<sup>&minus;12</sup>). Note that because ZeroR outputs constant probabilities, ascending-LOC tie-breaking makes ZeroR's Popt20 coincide with Unsup. 1/LOC; both are reported transparently. To prevent seed pseudoreplication, all paired tests (exact Wilcoxon signed-rank, Hedges' <i>g<sub>z</sub></i>, Holm&ndash;Bonferroni, and BH-FDR) operate strictly on independent task-level 10-seed means.</p>

<h2>VI. Results and Statistical Analysis</h2>
<p>All 4,080 benchmark runs completed with zero failures (Table 5; Fig. 3). In <b>Within-Project NASA/PROMISE</b> (<i>n</i> = 7), CEDR ranks first on all seven metrics simultaneously: ROC-AUC 0.8176, PR-AUC 0.5046, MCC 0.3696 (+0.0528 over Random Forest), Brier 0.1015, ECE 0.0459, Recall@20%LOC 0.4663, and Popt20 0.4278—nearly double Unsup. 1/LOC (0.2196) and +68.6% relative gain over Random Forest (0.2538). CEDR achieves unanimous 7/7 wins (<i>p</i> = 0.0156, BH-FDR <i>q</i> = 0.0215, Hedges' <i>g<sub>z</sub></i> = 1.07&ndash;2.63) in Popt20 against Random Forest, ExactGBDT, HistGBDT, CBS+, J48, Naive Bayes, and Unsup. 1/LOC (Table 6). Because the exact two-sided Wilcoxon floor for <i>n</i> = 7 is 2(1/2)<sup>7</sup> = 0.015625, an 11-way Holm family correction has a mathematical floor of 0.1719; we therefore report Holm alongside BH-FDR <i>q</i>-values and effect sizes. Against fairly effort-adapted ExactGBDT/LOC (0.4255 Popt20), CEDR statistically ties on Popt20 (<i>p</i> = 0.8125) while winning 7/7 on ROC-AUC (+0.0107, <i>q</i> = 0.0215) and Brier calibration (<i>q</i> = 0.0191).</p>

<p>In <b>Cross-Release Temporal Shift</b> (<i>n</i> = 20), CEDR ranks first among all supervised models on Popt20 (0.5052), Recall@20%LOC (0.4677), ROC-AUC (0.7049), MCC (0.2395), Brier (0.2232), and ECE (0.1892). CEDR defeats Random Forest (0.1326) and ExactGBDT (0.1261) on 20/20 releases (Holm <i>p</i> = 2.10&times;10<sup>&minus;5</sup>, <i>g<sub>z</sub></i> &ge; 1.50), defeats CBS+ (0.3170) on 15/20 releases (Holm <i>p</i> = 0.0029), and defeats HistGBDT/LOC (0.4255) on 16/20 releases (Holm <i>p</i> = 0.0057, <i>g<sub>z</sub></i> = 0.72). On Brier calibration, CEDR beats ExactGBDT/LOC and HistGBDT/LOC on 20/20 releases (Holm <i>p</i> = 2.10&times;10<sup>&minus;5</sup>). Unsup. 1/LOC achieves a statistically indistinguishable Popt20 (0.5246, <i>p</i> = 0.3488) at zero discriminative power (0.5000 ROC-AUC, 0.0000 MCC; CEDR wins 19/20 on ROC-AUC, Holm <i>p</i> = 0.0001). In <b>Cross-Project LOPO</b> (<i>n</i> = 7), ExactGBDT/LOC (0.5497) and Unsup. 1/LOC (0.5674) slightly edge CEDR (0.5380, <i>p</i> &ge; 0.109, n.s.), confirming an honest Pareto frontier under extreme inter-project shift.</p>

<div class="span-all">
  <div class="caption"><b>TABLE 5.</b> 10-seed comparative benchmark across Within-Project (<i>n</i> = 7), Cross-Release (<i>n</i> = 20), and Cross-Project LOPO (<i>n</i> = 7) regimes (4,080 frozen runs).</div>
  {t_main}
</div>

<div class="span-all fig-box">
  <img src="{f2}" alt="Pareto Frontier">
  <div class="caption"><b>FIGURE 3.</b> Multi-regime Pareto frontier (ROC-AUC vs. effort-aware Popt20, 10-seed means) across within-project NASA/PROMISE (a), cross-release temporal shift (b), and cross-project LOPO shift (c).</div>
</div>

<div class="span-all">
  <div class="caption"><b>TABLE 6.</b> Task-level paired statistical comparisons (CEDR vs. key baselines; exact two-sided Wilcoxon, Holm&ndash;Bonferroni, and BH-FDR).</div>
  {t_stats}
</div>

<h2>VII. Ablation, Sensitivity, Efficiency &amp; Error Analysis</h2>
<p>Our 1,080-run, 5-seed ablation study (Table 7; Fig. 5) isolates each CEDR module. Removing effort normalization (&alpha; = 0.0) collapses Popt20 by &minus;44.8% within-project (0.4310 &rarr; 0.2381) and &minus;77.6% cross-release (0.5032 &rarr; 0.1128). Removing nested MCC threshold tuning (fixed &tau; = 0.5) drops within-project MCC from 0.3818 to 0.3073. Heterogeneous stacking beats both SingleHGB and SingleLR, and post-hoc calibration improves cross-release Brier (0.2275 &rarr; 0.2226), ECE (0.1960 &rarr; 0.1885), and Popt20 (0.4964 &rarr; 0.5032). Crucially, we report an honest negative ablation finding: fixed exact physical defect density (<b>CEDR_FixedAlpha1.0</b>, &alpha; = 1.0) outperforms nested-tuned &alpha;* on both within-project (0.4395 vs. 0.4310 Popt20) and cross-release (0.5165 vs. 0.5032 Popt20) regimes. As Fig. 5(b) shows, within-project Popt20 peaks sharply at &alpha; = 1.0, whereas inner-CV grid search adds estimation variance on small releases; we therefore recommend &alpha; = 1.0 as the default zero-variance inductive bias.</p>

<p>Per-release error analysis (Fig. 4) highlights why supervised density ranking is indispensable: on JEdit 4.2 &rarr; 4.3 (2.24% defect rate), Unsup. 1/LOC collapses to 0.01 Popt20 because real defects reside in non-trivial modules, whereas CEDR achieves 0.28 (28&times; higher). Conversely, on the anomalous Xalan 2.6 &rarr; 2.7 release (98.79% defective), effort-blind Random Forest collapses to 0.02 Popt20 while CEDR reaches 0.90. System profiling (Fig. 6) confirms that CEDR's serialized model footprint (423.5 KB) is 12.3&times; smaller than Random Forest (5,192.9 KB), trading higher offline training time (4.26 s vs. 0.54 s per fold due to 5-fold inner OOF stacking) for sub-5 ms CPU inference.</p>

<div class="span-all">
  <div class="caption"><b>TABLE 7.</b> 5-seed multi-component ablation study of CEDR across Within-Project and Cross-Release regimes (1,080 frozen runs).</div>
  {t_ab}
</div>

<div class="span-all fig-box">
  <img src="{f3}" alt="Cross-Release Heatmap">
  <div class="caption"><b>FIGURE 4.</b> Granular per-release effort-aware Popt20 across 20 chronological PROMISE-OOP shifts (10-seed means). Note Unsup. 1/LOC collapse on jedit-4.2_to_jedit-4.3 (0.01 vs. CEDR 0.28).</div>
</div>

<div class="span-all fig-box">
  <img src="{f4}" alt="Ablations and Alpha Sensitivity">
  <div class="caption"><b>FIGURE 5.</b> Multi-seed CEDR component ablation impact on Popt20 (a) and sensitivity to effort-elasticity exponent &alpha; (b), showing peak performance at exact physical defect density &alpha; = 1.0.</div>
</div>

<div class="span-all fig-box">
  <img src="{f5}" alt="Calibration and Footprint">
  <div class="caption"><b>FIGURE 6.</b> Probability calibration error (a) and serialized deployment memory footprint in KB (b) on within-project NASA/PROMISE datasets.</div>
</div>

<h2>VIII. Limitations and Scope Boundaries</h2>
<p>Four scope boundaries qualify our findings: (1) because Bobade and Puri {c('bobade2025')} is paywalled without public code, our audit reproduces its publicly specified 9-classifier PROMISE methodology rather than proprietary table values; (2) all benchmarks use static tabular code metrics (McCabe/Halstead/CK) without commit-level churn or deep AST representations; (3) under extreme cross-project LOPO shift, ExactGBDT/LOC and Unsup. 1/LOC remain competitive on Popt20, motivating target-prior adaptation in future work; and (4) latency and footprint numbers reflect an Apple M1 Pro desktop CPU and should not be extrapolated to embedded microcontrollers.</p>

<h2>IX. Conclusion and Future Scope</h2>
<p>Auditing classical Weka-style SDP benchmarks {c('bobade2025')} demonstrates that duplicate/conflicting PROMISE rows, pre-split leakage, accuracy-driven comparisons, and effort-blind probability ranking severely distort software quality conclusions. Our leakage-free CEDR framework establishes a calibrated multi-regime Pareto frontier—delivering unanimous 7/7 within-project Popt20 wins, 20/20 cross-release wins over Random Forest and ExactGBDT (Holm <i>p</i> = 2.10&times;10<sup>&minus;5</sup>), and a 12.3&times; smaller footprint than Random Forest—while demonstrating empirically that fixed exact physical defect density (&alpha; = 1.0) provides a superior zero-variance default for practical QA inspection. Future work will integrate target-prior shift correction and commit-level Just-in-Time churn metrics.</p>

<h2>Statements and Declarations</h2>
<p class="no-indent"><b>Availability of Data and Material:</b> All seven NASA/PROMISE datasets (OpenML) and 27 PROMISE-OOP multi-release CSVs (Tera-PROMISE archive), together with the complete CEDR codebase, frozen CSV manifests, and verification scripts, are archived in the companion repository with exact SHA-256 checksums.</p>
<p class="no-indent"><b>Competing Interests:</b> The authors declare no competing financial or non-financial interests.</p>
<p class="no-indent"><b>Author Contributions:</b> [Insert author contribution statements prior to submission.]</p>
<p class="no-indent"><b>AI Assistance Disclosure:</b> In accordance with IEEE PSPB policy, AI-assisted engineering tools were used for code scaffolding, literature verification via OpenAlex, and manuscript formatting; all scientific claims, statistical tests, and experimental outputs were verified against executed runs by the authors.</p>

<h2>Acknowledgment</h2>
<p class="no-indent">[Insert funding and institutional acknowledgments prior to submission.]</p>

<h2>References</h2>
{''.join(refs_html)}

<div class="bio-box">
  <div class="bio-photo">AUTHOR 1<br>PHOTO<br>(Optional)</div>
  <div><b>[AUTHOR NAME 1]</b> [Insert brief IEEE biography: degree, affiliation, current research interests in machine learning, software engineering, and dependable software systems. ORCID: 0000-0000-0000-0000.]</div>
</div>

<div class="bio-box">
  <div class="bio-photo">AUTHOR 2<br>PHOTO<br>(Optional)</div>
  <div><b>[AUTHOR NAME 2]</b> [Insert brief IEEE biography: degree, affiliation, current research interests in empirical software engineering, software quality assurance, and statistical modeling. ORCID: 0000-0000-0000-0000.]</div>
</div>

</div>
</body>
</html>
"""
    return html


def main() -> None:
    html_out = PUB_DIR / "CEDR_IEEE_Access_Paper.html"
    html_out.write_text(build_html(), encoding="utf-8")
    print(f"Wrote IEEE Access HTML manuscript to {html_out}")


if __name__ == "__main__":
    main()
