"""Generate a clean, Google-Docs-ready IEEE Access styled Word document (.docx).

Embeds all 7 structured tables, Algorithm 1, numbered equations (1)-(8),
all 6 high-resolution 300-DPI figures, and all 36 DOI-verified IEEE references.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PUB_DIR = Path("research/publication")
FIG_DIR = PUB_DIR / "final_figures"
TAB_DIR = PUB_DIR / "final_tables"
LIT_CSV = Path("research/literature/literature_database.csv")
OUT_DOCX = PUB_DIR / "CEDR_IEEE_Access_Paper.docx"

IEEE_BLUE = RGBColor(0x00, 0x62, 0x9B)
DARK_TEXT = RGBColor(0x1A, 0x1A, 0x1A)
MUTED_TEXT = RGBColor(0x44, 0x44, 0x44)

CITED_KEYS = [
    "bobade2025", "fenton1999", "menzies2006", "lessmann2008", "hall2011",
    "shepperd2013", "shepperd2014", "tantithamthavorn2016", "tantithamthavorn2018",
    "tantithamthavorn2018a", "chawla2002", "chicco2020", "wang2013", "laradji2014",
    "mende2010", "kamei2012", "yang2016", "huang2017", "huang2018", "chen2017",
    "bennin2016", "yu2019", "ni2020", "zimmermann2009", "rahman2012", "herbold2013",
    "herbold2017", "hosseini2017", "zhou2018", "chen2016", "giray2022", "zhao2023",
    "khalid2023", "mehmood2023", "ali2024", "villoth2025",
]


def set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="111111"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="111111"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text.upper())
    r.bold = True
    r.font.name = "Arial"
    r.font.size = Pt(10.5)
    r.font.color.rgb = IEEE_BLUE


def add_subsection_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.italic = True
    r.font.name = "Arial"
    r.font.size = Pt(9.5)
    r.font.color.rgb = DARK_TEXT


def add_body_p(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(10)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    r.font.color.rgb = DARK_TEXT


def add_equation(doc: Document, eq_text: str, num: int) -> None:
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c0, c1 = tbl.rows[0].cells
    c0.width = Inches(6.0)
    c1.width = Inches(0.7)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(3)
    p0.paragraph_format.space_after = Pt(3)
    r0 = p0.add_run(eq_text)
    r0.italic = True
    r0.font.name = "Times New Roman"
    r0.font.size = Pt(10)

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(3)
    p1.paragraph_format.space_after = Pt(3)
    r1 = p1.add_run(f"({num})")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(9.5)


def add_caption(doc: Document, label: str, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r1 = p.add_run(label + " ")
    r1.bold = True
    r1.font.name = "Arial"
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = IEEE_BLUE
    r2 = p.add_run(text)
    r2.font.name = "Arial"
    r2.font.size = Pt(8.5)
    r2.font.color.rgb = DARK_TEXT


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    highlight_token: str | None = None,
    font_size: float = 7.8,
) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header row
    hdr_cells = tbl.rows[0].cells
    for j, h in enumerate(headers):
        set_cell_shading(hdr_cells[j], "F2F7FB")
        p = hdr_cells[j].paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Arial"
        r.font.size = Pt(font_size)
        r.font.color.rgb = DARK_TEXT

    # Data rows
    for i, row_vals in enumerate(rows, 1):
        cells = tbl.rows[i].cells
        is_hl = highlight_token is not None and any(highlight_token in str(v) for v in row_vals)
        for j, v in enumerate(row_vals):
            if is_hl:
                set_cell_shading(cells[j], "EBF4FA")
            p = cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            r = p.add_run(str(v))
            r.bold = is_hl
            r.font.name = "Arial"
            r.font.size = Pt(font_size)
            r.font.color.rgb = IEEE_BLUE if is_hl else DARK_TEXT

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)


def add_csv_table(doc: Document, csv_path: Path, highlight_token: str | None = None, font_size: float = 7.5) -> None:
    df = pd.read_csv(csv_path)
    add_styled_table(
        doc,
        list(df.columns),
        [[str(x) for x in r] for r in df.to_numpy()],
        highlight_token=highlight_token,
        font_size=font_size,
    )


def add_figure(doc: Document, img_path: Path, fig_label: str, caption: str, width_in: float = 6.4) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(1)
    p_cap.paragraph_format.space_after = Pt(7)
    r1 = p_cap.add_run(fig_label + " ")
    r1.bold = True
    r1.font.name = "Arial"
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = IEEE_BLUE
    r2 = p_cap.add_run(caption)
    r2.font.name = "Arial"
    r2.font.size = Pt(8.5)
    r2.font.color.rgb = DARK_TEXT


def main() -> None:
    bib_df = pd.read_csv(LIT_CSV)
    bib = {r["cite_key"]: r.to_dict() for _, r in bib_df.iterrows()}
    k2n = {k: i + 1 for i, k in enumerate(CITED_KEYS)}

    def c(*keys: str) -> str:
        return "[" + "], [".join(str(k2n[k]) for k in keys) + "]"

    doc = Document()

    # Page margins (0.75 in for clean IEEE Access proportions in Google Docs)
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)
        sec.different_first_page_header_footer = True
        # Running header on pages 2+
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rh1 = hdr.add_run("IEEE Access  |  ")
        rh1.bold = True
        rh1.font.name = "Arial"
        rh1.font.size = Pt(8.5)
        rh1.font.color.rgb = IEEE_BLUE
        rh2 = hdr.add_run("Author et al.: Beyond Accuracy and Data Leakage in Software Defect Prediction (CEDR)")
        rh2.font.name = "Arial"
        rh2.font.size = Pt(8)
        rh2.font.color.rgb = MUTED_TEXT

    # Masthead banner
    p_top = doc.add_paragraph()
    p_top.paragraph_format.space_after = Pt(4)
    rt1 = p_top.add_run("IEEE Access   ")
    rt1.bold = True
    rt1.font.name = "Arial"
    rt1.font.size = Pt(15)
    rt1.font.color.rgb = IEEE_BLUE
    rt2 = p_top.add_run("RESEARCH ARTICLE  |  Foundational Audit DOI: 10.1109/ICMLAS64557.2025.10968410")
    rt2.bold = True
    rt2.font.name = "Arial"
    rt2.font.size = Pt(8.5)
    rt2.font.color.rgb = MUTED_TEXT

    # Title
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(4)
    p_title.paragraph_format.space_after = Pt(8)
    r_ti = p_title.add_run(
        "Beyond Accuracy and Data Leakage in Software Defect Prediction: "
        "Calibrated Effort-Aware Defect Density Ranking Under Within-Project, "
        "Cross-Release, and Cross-Project Shift"
    )
    r_ti.bold = True
    r_ti.font.name = "Arial"
    r_ti.font.size = Pt(16.5)
    r_ti.font.color.rgb = IEEE_BLUE

    # Authors
    p_au = doc.add_paragraph()
    p_au.paragraph_format.space_after = Pt(2)
    r_au = p_au.add_run("[AUTHOR NAME 1]¹ AND [AUTHOR NAME 2]¹")
    r_au.bold = True
    r_au.font.name = "Arial"
    r_au.font.size = Pt(10)

    p_af = doc.add_paragraph()
    p_af.paragraph_format.space_after = Pt(2)
    r_af = p_af.add_run("¹[Department, University/Institution Name, City, Postal Code, Country]\nCorresponding author: [Author Name 1] ([email@institution.edu])")
    r_af.font.name = "Arial"
    r_af.font.size = Pt(8.5)
    r_af.font.color.rgb = MUTED_TEXT

    # Abstract & Index Terms box
    abs_tbl = doc.add_table(rows=2, cols=1)
    abs_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_cell_shading(abs_tbl.rows[0].cells[0], "F4F8FB")
    set_cell_shading(abs_tbl.rows[1].cells[0], "F4F8FB")

    pa = abs_tbl.rows[0].cells[0].paragraphs[0]
    pa.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pa.paragraph_format.space_before = Pt(4)
    pa.paragraph_format.space_after = Pt(4)
    ra1 = pa.add_run("ABSTRACT  ")
    ra1.bold = True
    ra1.font.name = "Arial"
    ra1.font.size = Pt(9)
    ra1.font.color.rgb = IEEE_BLUE
    ra2 = pa.add_run(
        "Software Defect Prediction (SDP) aims to allocate scarce quality assurance (QA) inspection effort "
        "to fault-prone modules early in the software lifecycle. Recent machine learning SDP benchmarks—"
        "exemplified by Bobade and Puri (IEEE ICMLAS 2025)—evaluate classical Weka-family classifiers on "
        "PROMISE repository datasets using feature selection and classification accuracy. In this study, we "
        "conduct a forensic data-quality and methodological audit across seven canonical NASA/PROMISE "
        "datasets (18,049 modules) and 27 multi-release PROMISE object-oriented (OOP) releases, uncovering "
        "severe validity threats: up to 42.53% exact duplicate rows (KC1), 22.61% contradictory feature-label "
        "rows (KC2), and pre-split preprocessing/SMOTE leakage that inflates Random Forest Matthews Correlation "
        "Coefficient (MCC) from 0.2949 to 0.8162 (+0.5213) while inverting classifier rankings. Furthermore, "
        "under strict leakage sanitization, the highest-AUC classical baseline (Logistic Regression, ROC-AUC "
        "0.7991) achieves only 0.2030 normalized effort-aware Popt20—worse than a trivial majority baseline "
        "(ZeroR, 0.2197)—because raw defect probabilities correlate with lines of code (LOC). To resolve "
        "these failures, we propose CEDR (Calibrated Effort-Aware Defect Density Ranker), a strictly "
        "leakage-free framework combining monotone signed-log1p compression, heterogeneous gradient-boosted "
        "and linear log-odds stacking, inner out-of-fold post-hoc probability calibration, and effort-aware "
        "defect-density ranking. Across 4,080 frozen 10-seed benchmark runs spanning within-project (n = 7), "
        "chronological cross-release (n = 20), and leave-one-project-out cross-project (n = 7) regimes, CEDR "
        "ranks first on all seven evaluation metrics simultaneously within-project (ROC-AUC 0.8176, MCC "
        "0.3696, Brier 0.1015, Recall@20%LOC 0.4663, Popt20 0.4278; 12.3× smaller memory footprint than "
        "Random Forest) and ranks first among all supervised models under cross-release shift (Popt20 0.5052, "
        "20/20 wins over Random Forest and ExactGBDT, Holm–Bonferroni p = 2.10×10⁻⁵; 16/20 wins over "
        "HistGBDT/LOC, Holm p = 0.0057). We honestly characterize the Pareto frontier against unsupervised "
        "1/LOC ranking under severe distribution shift and report a key negative ablation finding: exact "
        "physical defect density (α = 1.0) outperforms nested-tuned effort elasticity (α*) by +0.0085 to "
        "+0.0133 Popt20 due to small-release estimation variance."
    )
    ra2.font.name = "Times New Roman"
    ra2.font.size = Pt(9.5)

    pi = abs_tbl.rows[1].cells[0].paragraphs[0]
    pi.paragraph_format.space_before = Pt(2)
    pi.paragraph_format.space_after = Pt(4)
    ri1 = pi.add_run("INDEX TERMS  ")
    ri1.bold = True
    ri1.font.name = "Arial"
    ri1.font.size = Pt(9)
    ri1.font.color.rgb = IEEE_BLUE
    ri2 = pi.add_run(
        "Calibration, cross-release generalization, data leakage audit, effort-aware defect prediction, "
        "gradient boosting, PROMISE repository, software defect prediction, software quality assurance."
    )
    ri2.font.name = "Times New Roman"
    ri2.font.size = Pt(9.5)

    # Section I
    add_section_heading(doc, "I. Introduction")
    add_body_p(
        doc,
        f"Software Defect Prediction (SDP) leverages historical static code metrics to prioritize fault-prone "
        f"software modules prior to release, reducing testing and maintenance expenditure {c('fenton1999', 'menzies2006', 'hall2011')}. "
        f"Despite two decades of empirical software engineering research, recent machine learning SDP benchmarks—"
        f"such as Bobade and Puri {c('bobade2025')}—continue to evaluate classical Weka-family classifiers "
        f"(Support Vector Machines, Random Forest, Logistic Regression, Naive Bayes, Multilayer Perceptron, "
        f"Decision Stump, J48, Lazy IBK, and ZeroR) on PROMISE repository datasets using feature selection "
        f"and overall classification accuracy {c('khalid2023', 'mehmood2023', 'ali2024', 'villoth2025')}."
    )
    add_body_p(
        doc,
        f"However, evaluating SDP through uncleaned PROMISE splits, effort-blind probability ranking, and "
        f"accuracy masks four critical failure modes that break practical software quality assurance (QA): "
        f"(1) raw NASA/PROMISE archives contain up to 42.53% exact duplicate rows and 22.61% contradictory "
        f"feature-label rows {c('shepperd2013')}; (2) pre-split scaling, feature selection, and SMOTE oversampling "
        f"{c('chawla2002')} leak test-fold structure and invert classifier rankings {c('tantithamthavorn2018a')}; "
        f"(3) under 6.9%–20.5% defect prevalence, a trivial ZeroR classifier achieves 83.97% accuracy with 0.0000 "
        f"Matthews Correlation Coefficient (MCC) {c('chicco2020')}; and (4) ranking modules by raw defect "
        f"probability directs QA engineers toward massive files, exhausting a 20% lines-of-code (LOC) inspection "
        f"budget while missing over 70% of defective modules {c('mende2010', 'kamei2012', 'yang2016')}."
    )
    add_body_p(doc, "The main contributions of this study are summarized as follows:")
    for prefix, desc in [
        ("1) Forensic Data-Quality & Leakage Audit: ", f"We audit seven NASA/PROMISE datasets (18,049 modules) and 27 PROMISE-OOP releases, reproducing all nine classifiers in Bobade and Puri {c('bobade2025')} under leaky vs. sanitized regimes and cataloging seven concrete discrepancies (D1–D7)."),
        ("2) Leakage-Free Calibrated Density Ranking (CEDR): ", "We formulate a strictly in-fold pipeline combining signed-log1p compression, heterogeneous gradient-boosted and linear log-odds stacking, cross-fitted Platt/Isotonic calibration, and effort-aware defect-density scoring."),
        ("3) Multi-Regime 10-Seed Benchmark (4,080 Runs): ", "We evaluate CEDR against 11 fair baselines—including unsupervised 1/LOC, CBS+, and effort-adapted GBDTs—across within-project (n = 7), chronological cross-release (n = 20), and cross-project LOPO (n = 7) regimes with zero seed pseudoreplication."),
        ("4) Honest Pareto & Negative Ablation Insights (1,080 Runs): ", "We characterize exact Pareto trade-offs under severe shift and prove empirically that fixed exact physical defect density (α = 1.0) outperforms nested-tuned α* due to small-release estimation variance."),
    ]:
        add_body_p(doc, desc, bold_prefix=prefix)

    add_caption(doc, "TABLE 1.", "List of abbreviations used in the paper.")
    add_styled_table(
        doc,
        ["Abbreviation", "Full Term"],
        [
            ["BH-FDR", "Benjamini–Hochberg False Discovery Rate"],
            ["CBS+", "Classify-Before-Sorting Plus Effort-Aware Ranker"],
            ["CEDR", "Calibrated Effort-Aware Defect Density Ranker"],
            ["CK", "Chidamber–Kemerer Object-Oriented Metrics"],
            ["CV / OOF", "Cross-Validation / Out-of-Fold"],
            ["ECE", "Expected Calibration Error"],
            ["GBDT", "Gradient Boosted Decision Trees"],
            ["LOC", "Lines of Code"],
            ["LOPO", "Leave-One-Project-Out Cross-Project Shift"],
            ["MCC", "Matthews Correlation Coefficient"],
            ["Popt20", "Normalized Area Under Effort-Aware Curve at 20% LOC"],
            ["QA / SDP", "Quality Assurance / Software Defect Prediction"],
            ["SMOTE", "Synthetic Minority Over-sampling Technique"],
        ],
        font_size=8.2,
    )

    # Section II
    add_section_heading(doc, "II. Literature Survey")
    add_body_p(
        doc,
        f"Classical SDP studies established static code attributes (McCabe cyclomatic complexity, Halstead "
        f"effort/volume, and Chidamber–Kemerer metrics) as predictors of fault-prone modules {c('fenton1999', 'menzies2006', 'lessmann2008', 'hall2011')}. "
        f"Subsequent empirical audits revealed critical threats to validity: Shepperd et al. {c('shepperd2013')} "
        f"exposed pervasive duplicate and contradictory rows in NASA MDP datasets and later showed that "
        f"researcher bias accounts for greater variance than classifier selection {c('shepperd2014')}. "
        f"Tantithamthavorn et al. quantified validation optimism {c('tantithamthavorn2016')}, automated parameter "
        f"optimization sensitivity {c('tantithamthavorn2018')}, and class-rebalancing miscalibration "
        f"{c('wang2013', 'tantithamthavorn2018a', 'laradji2014')}. Although recent deep learning SDP surveys "
        f"{c('giray2022', 'zhao2023')} explore AST and token embeddings, regularized tree ensembles {c('chen2016')} "
        f"remain highly competitive on tabular benchmarks."
    )
    add_body_p(
        doc,
        f"Because QA inspection cost grows with module size, Mende and Koschke {c('mende2010')} and Kamei et al. "
        f"{c('kamei2012')} introduced effort-aware evaluation (Recall@20%LOC and Popt20). Yang et al. {c('yang2016')} "
        f"showed that simple unsupervised 1/LOC ranking can rival complex supervised models on effort-aware metrics, "
        f"motivating hybrid methods such as CBS+ {c('huang2017', 'huang2018')}, multi-objective optimization "
        f"{c('chen2017')}, learning-to-rank {c('yu2019')}, and cross-release/cross-project effort-aware studies "
        f"{c('bennin2016', 'ni2020')}. Cross-project studies {c('zimmermann2009', 'rahman2012', 'herbold2013', 'herbold2017', 'hosseini2017', 'zhou2018')} "
        f"further confirmed sharp degradation under covariate and prior shift (Table 2)."
    )

    add_caption(doc, "TABLE 2.", "Summary of representative machine learning and effort-aware software defect prediction studies.")
    add_styled_table(
        doc,
        ["Year [Ref.]", "Models / Method", "Evaluation Scope", "Effort-Aware", "Calibration & Leakage Audit"],
        [
            [f"2008 {c('lessmann2008')}", "22 classical ML classifiers", "Within-project NASA MDP", "No (ROC-AUC)", "Pre-Shepperd raw NASA splits"],
            [f"2013 {c('shepperd2013')}", "Data-quality audit", "NASA MDP repository", "No", "Identified duplicates & label conflicts"],
            [f"2016 {c('yang2016')}", "Unsupervised 1/LOC (LT)", "Just-in-Time commits", "Yes (Popt20)", "No probability calibration"],
            [f"2018 {c('huang2018')}", "CBS+ (LR + 1/LOC)", "Effort-aware JIT SDP", "Yes (Popt20)", "Unweighted LR threshold 0.5"],
            [f"2018 {c('tantithamthavorn2018a')}", "SMOTE / Rebalancing audit", "101 SDP datasets", "No", "Showed rebalancing harms calibration"],
            [f"2020 {c('ni2020')}", "EASC (Supervised vs Unsup.)", "Cross-project EADP", "Yes (Popt20)", "No cross-fitted Brier calibration"],
            [f"2025 {c('bobade2025')}", "9 Weka classifiers + FS", "PROMISE repository", "No (Accuracy)", "Vulnerable to D1–D7 (audited here)"],
            ["2026 (Ours)", "CEDR (Calibrated Density Stack)", "Within + Cross-Release + LOPO", "Yes (Popt20, Rec@20%)", "Full Shepperd + In-Fold + Perturbation Gate"],
        ],
        highlight_token="2026 (Ours)",
        font_size=7.8,
    )

    # Section III
    add_section_heading(doc, "III. Forensic Audit of Foundational Baseline")
    add_body_p(
        doc,
        f"The full PDF of Bobade and Puri {c('bobade2025')} is subscription-gated on IEEE Xplore with no public "
        f"repository; strictly honoring zero-fabrication integrity, we never estimate paywalled numbers and instead "
        f"audit the publicly verified specification (nine Weka-family classifiers on PROMISE datasets emphasizing "
        f"feature selection and accuracy). Auditing seven NASA/PROMISE datasets (18,049 raw modules; Table 3) and "
        f"27 PROMISE-OOP releases exposes seven concrete discrepancies (D1–D7): "
        f"(D1) exact duplicate rows account for 42.53% of KC1, 28.16% of KC2, 18.13% of JM1, and 13.98% of PC1; "
        f"(D2) contradictory feature-label rows account for 22.61% of KC2 and 12.00% of KC1 {c('shepperd2013')}; "
        f"(D3) ZeroR achieves 83.97% sanitized accuracy with 0.0000 MCC, beating J48 (83.09%), MLP (83.25%), and "
        f"Naive Bayes (76.38%); "
        f"(D4) pre-split global scaling, mutual-information selection, and SMOTE inflate Random Forest MCC from "
        f"0.2949 to 0.8162 (+0.5213) and Lazy IBK from 0.2658 to 0.7233 (+0.4575), inverting the true sanitized "
        f"ranking where Logistic Regression (0.7991 ROC-AUC, 0.3167 MCC) beats Random Forest (0.7901, 0.2949); "
        f"(D5) sanitized Logistic Regression achieves only 0.2030 Popt20 (worse than ZeroR at 0.2197); "
        f"(D6) PC4 contains 111 rows with LOC ≤ 0; and "
        f"(D7) chronological PROMISE-OOP releases swing dramatically (POI: 59.5% → 11.8% → 64.4%; JEdit: 33.1% → 2.2%). "
        f"Fig. 2 visualizes D1, D2, and D4."
    )
    add_caption(doc, "TABLE 3.", "Forensic data-quality audit of the seven canonical NASA/PROMISE static-metric datasets (18,049 raw modules).")
    add_csv_table(doc, TAB_DIR / "table1_data_quality.csv", font_size=8.0)
    add_figure(
        doc,
        FIG_DIR / "fig1_leakage_audit.png",
        "FIGURE 2.",
        f"Forensic audit of NASA/PROMISE data-quality contamination (a) and pre-split leakage inflation with classifier ranking inversion across the nine Bobade and Puri {c('bobade2025')} classifiers (b).",
    )

    # Section IV
    add_section_heading(doc, "IV. Proposed Methodology (CEDR)")
    add_body_p(
        doc,
        "Fig. 1 presents the end-to-end architecture of CEDR, and Algorithm 1 formalizes its strictly in-fold "
        "execution workflow. Every transformation, meta-weight, post-hoc calibrator, effort-elasticity exponent "
        "α*, and decision threshold τ* is learned exclusively inside the training split D_tr with zero test-set exposure."
    )
    add_figure(
        doc,
        FIG_DIR / "fig0_cedr_architecture.png",
        "FIGURE 1.",
        "Overall framework of the proposed leakage-free CEDR (Calibrated Effort-Aware Defect Density Ranker) system.",
    )

    # Algorithm 1 box
    algo_tbl = doc.add_table(rows=2, cols=1)
    algo_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(algo_tbl)
    set_cell_shading(algo_tbl.rows[0].cells[0], "F2F7FB")
    p_ah = algo_tbl.rows[0].cells[0].paragraphs[0]
    r_ah = p_ah.add_run("Algorithm 1: Workflow of the Proposed CEDR Model")
    r_ah.bold = True
    r_ah.font.name = "Arial"
    r_ah.font.size = Pt(9)

    p_ab = algo_tbl.rows[1].cells[0].paragraphs[0]
    p_ab.paragraph_format.line_spacing = 1.15
    algo_lines = [
        "1:  Input: Training set D_tr = {(x_i, e_i, y_i)}, test set (X_te, e_te), budget B = 0.20.",
        "2:  Sanitize: Enforce e_i = max(LOC_i, 1); assert train/test index disjointness.",
        "3:  Inner OOF Stacking (K = 5 stratified folds strictly inside D_tr):",
        "4:      Fit MedianImputer → SignedLog1p → StandardScaler on inner train fold.",
        "5:      Fit HistGBDT, ExactGBDT, and L2-LR; record inner OOF probabilities Z_oof.",
        "6:  Meta-Combiner: Fit L2-LR on logit(Z_oof); revert to uniform mean if any w_m < 0.",
        "7:  Post-Hoc Calibration: Cross-fit Platt & Isotonic on p_raw^oof; select lowest-Brier calibrator g*.",
        "8:  Effort-Elasticity & Threshold Selection:",
        "9:      Select α* ∈ {0.0, 0.25, …, 1.5} maximizing inner OOF Popt20 (or fix α = 1.0 default).",
        "10:     Select τ* ∈ [0.10, 0.90] maximizing inner OOF MCC.",
        "11: Refit & Score: Refit base pipelines on full D_tr; output p_cal(X_te) and s_α*(X_te, e_te) = p_cal / e_te^α*.",
    ]
    r_ab = p_ab.add_run("\n".join(algo_lines))
    r_ab.font.name = "Courier New"
    r_ab.font.size = Pt(8.2)

    add_subsection_heading(doc, "A. Mathematical Formulation & Evaluation Metrics")
    add_body_p(doc, "Given static features x_i ∈ ℝ^d and sanitized effort e_i = max(LOC_i, 1), CEDR applies signed-log1p compression, non-negative log-odds stacking, inner cross-fitted calibration, and calibrated defect-density ranking:")
    add_equation(doc, "x̃_ij = sign(x_ij) · ln(1 + |x_ij|)", 1)
    add_equation(doc, "p̂_raw(x) = σ(w_0 + Σ_{m=1..3} w_m · logit(f_m(x))),   w_m ≥ 0", 2)
    add_equation(doc, "p̂_cal(x) = g*(p̂_raw(x)),   g* = argmin_{g ∈ {Platt, Iso, Id}} Brier_oof(g)", 3)
    add_equation(doc, "s_α(x_i, e_i) = p̂_cal(x_i) / e_i^α", 4)
    add_equation(doc, "C_E(π, k) = (1/E) Σ_{j=1..k} e_{π(j)},    C_Y(π, k) = (1/D) Σ_{j=1..k} y_{π(j)}", 5)
    add_equation(doc, "Popt20(π) = 1 − [A(π_opt, B) − A(π, B)] / [A(π_opt, B) − A(π_worst, B)]", 6)
    add_equation(doc, "MCC = (TP·TN − FP·FN) / √[(TP+FP)(TP+FN)(TN+FP)(TN+FN)]", 7)
    add_equation(doc, "Brier = (1/N) Σ (p̂_i − y_i)²,    ECE = Σ_{b=1..10} (|B_b|/N) |acc(B_b) − conf(B_b)|", 8)

    add_caption(doc, "TABLE 4.", "Frozen CEDR hyperparameters and configuration (configs/benchmark_v1.yaml).")
    add_styled_table(
        doc,
        ["Component", "Frozen Parameter Setting"],
        [
            ["HistGBDT Base", "max_iter=150, lr=0.05, max_leaf_nodes=15, min_samples_leaf=10, l2=1.0"],
            ["ExactGBDT Base", "n_estimators=120, lr=0.05, max_depth=3, subsample=0.8, min_leaf=8"],
            ["Linear Base", "L2 LogisticRegression (C=0.5, max_iter=1000)"],
            ["Inner OOF / Calib", "5-fold StratifiedKFold; Platt vs. Isotonic vs. Identity (OOF Brier)"],
            ["Elasticity & Tau", "α ∈ {0.0, 0.25, …, 1.5} (default α=1.0); τ* ∈ [0.10, 0.90] (OOF MCC)"],
            ["Reproducibility", "10 fixed seeds (42–51), Apple M1 Pro (8 cores, 16 GB RAM, Python 3.11)"],
        ],
        font_size=8.2,
    )

    # Section V
    add_section_heading(doc, "V. Experimental Setup & Validity Controls")
    add_body_p(
        doc,
        f"All experiments execute deterministically across 10 random seeds (42–51) over three disjoint regimes: "
        f"(1) Within-Project NASA/PROMISE (7 Shepperd-cleaned datasets, 5-fold stratified CV); "
        f"(2) Cross-Release Temporal Shift (20 chronological PROMISE-OOP pairs v_t → v_(t+1) across Ant, Camel, "
        f"JEdit, Lucene, POI, Xalan, and Xerces); and "
        f"(3) Cross-Project LOPO Shift (7 leave-one-project-out splits). We compare CEDR against 11 fair baselines: "
        f"five sanitized Bobade and Puri {c('bobade2025')} baselines (ZeroR, Naive Bayes, J48, Logistic Regression, "
        f"Random Forest), two effort-blind modern GBDTs (HistGBDT, ExactGBDT), two strong effort-aware literature "
        f"baselines (Unsup. 1/LOC {c('yang2016')} and CBS+ {c('huang2018')}), and two fairly effort-adapted GBDTs "
        f"(HistGBDT/LOC, ExactGBDT/LOC) given identical signed-log1p preprocessing and LOC normalization. Six automated "
        f"pytest checks verify Shepperd cleaning, index disjointness, determinism, and test-row perturbation invariance "
        f"(tolerance 10⁻¹²). Because ZeroR outputs constant probabilities, ascending-LOC tie-breaking causes ZeroR's "
        f"Popt20 to coincide with Unsup. 1/LOC; both are reported transparently. To prevent seed pseudoreplication, "
        f"all paired tests operate strictly on independent task-level 10-seed means."
    )

    # Section VI
    add_section_heading(doc, "VI. Results and Statistical Analysis")
    add_body_p(
        doc,
        "All 4,080 benchmark runs completed with zero failures (Table 5; Fig. 3). In Within-Project NASA/PROMISE "
        "(n = 7), CEDR ranks first on all seven metrics simultaneously: ROC-AUC 0.8176, PR-AUC 0.5046, MCC 0.3696 "
        "(+0.0528 over Random Forest), Brier 0.1015, ECE 0.0459, Recall@20%LOC 0.4663, and Popt20 0.4278—nearly "
        "double Unsup. 1/LOC (0.2196) and +68.6% relative gain over Random Forest (0.2538). CEDR achieves unanimous "
        "7/7 wins (p = 0.0156, BH-FDR q = 0.0215, Hedges' g_z = 1.07–2.63) in Popt20 against Random Forest, "
        "ExactGBDT, HistGBDT, CBS+, J48, Naive Bayes, and Unsup. 1/LOC (Table 6). Against fairly effort-adapted "
        "ExactGBDT/LOC (0.4255 Popt20), CEDR statistically ties on Popt20 (p = 0.8125) while winning 7/7 on ROC-AUC "
        "(+0.0107, q = 0.0215) and Brier calibration (q = 0.0191)."
    )
    add_body_p(
        doc,
        "In Cross-Release Temporal Shift (n = 20), CEDR ranks first among all supervised models on Popt20 (0.5052), "
        "Recall@20%LOC (0.4677), ROC-AUC (0.7049), MCC (0.2395), Brier (0.2232), and ECE (0.1892). CEDR defeats "
        "Random Forest (0.1326) and ExactGBDT (0.1261) on 20/20 releases (Holm p = 2.10×10⁻⁵, g_z ≥ 1.50), defeats "
        "CBS+ (0.3170) on 15/20 releases (Holm p = 0.0029), and defeats HistGBDT/LOC (0.4255) on 16/20 releases "
        "(Holm p = 0.0057, g_z = 0.72). On Brier calibration, CEDR beats ExactGBDT/LOC and HistGBDT/LOC on 20/20 "
        "releases (Holm p = 2.10×10⁻⁵). Unsup. 1/LOC achieves a statistically indistinguishable Popt20 (0.5246, "
        "p = 0.3488) at zero discriminative power (0.5000 ROC-AUC, 0.0000 MCC; CEDR wins 19/20 on ROC-AUC, Holm "
        "p = 0.0001). In Cross-Project LOPO (n = 7), ExactGBDT/LOC (0.5497) and Unsup. 1/LOC (0.5674) slightly edge "
        "CEDR (0.5380, p ≥ 0.109, n.s.), confirming an honest Pareto frontier under extreme inter-project shift."
    )

    add_caption(doc, "TABLE 5.", "10-seed comparative benchmark across Within-Project (n = 7), Cross-Release (n = 20), and Cross-Project LOPO (n = 7) regimes (4,080 frozen runs).")
    add_csv_table(doc, TAB_DIR / "table2_main_benchmark.csv", highlight_token="CEDR (Ours)", font_size=7.2)
    add_figure(
        doc,
        FIG_DIR / "fig2_pareto_frontier.png",
        "FIGURE 3.",
        "Multi-regime Pareto frontier (ROC-AUC vs. effort-aware Popt20, 10-seed means) across within-project NASA/PROMISE (a), cross-release temporal shift (b), and cross-project LOPO shift (c).",
    )
    add_caption(doc, "TABLE 6.", "Task-level paired statistical comparisons (CEDR vs. key baselines; exact two-sided Wilcoxon, Holm–Bonferroni, and BH-FDR).")
    add_csv_table(doc, TAB_DIR / "table3_paired_statistics.csv", font_size=7.0)

    # Section VII
    add_section_heading(doc, "VII. Ablation, Sensitivity, Efficiency & Error Analysis")
    add_body_p(
        doc,
        "Our 1,080-run, 5-seed ablation study (Table 7; Fig. 5) isolates each CEDR module. Removing effort "
        "normalization (α = 0.0) collapses Popt20 by −44.8% within-project (0.4310 → 0.2381) and −77.6% "
        "cross-release (0.5032 → 0.1128). Removing nested MCC threshold tuning (fixed τ = 0.5) drops within-project "
        "MCC from 0.3818 to 0.3073. Heterogeneous stacking beats both SingleHGB and SingleLR, and post-hoc "
        "calibration improves cross-release Brier (0.2275 → 0.2226), ECE (0.1960 → 0.1885), and Popt20 (0.4964 → "
        "0.5032). Crucially, we report an honest negative ablation finding: fixed exact physical defect density "
        "(CEDR_FixedAlpha1.0, α = 1.0) outperforms nested-tuned α* on both within-project (0.4395 vs. 0.4310 Popt20) "
        "and cross-release (0.5165 vs. 0.5032 Popt20) regimes. As Fig. 5(b) shows, within-project Popt20 peaks "
        "sharply at α = 1.0, whereas inner-CV grid search adds estimation variance on small releases; we therefore "
        "recommend α = 1.0 as the default zero-variance inductive bias."
    )
    add_body_p(
        doc,
        "Per-release error analysis (Fig. 4) highlights why supervised density ranking is indispensable: on JEdit "
        "4.2 → 4.3 (2.24% defect rate), Unsup. 1/LOC collapses to 0.01 Popt20 because real defects reside in "
        "non-trivial modules, whereas CEDR achieves 0.28 (28× higher). Conversely, on the anomalous Xalan 2.6 → 2.7 "
        "release (98.79% defective), effort-blind Random Forest collapses to 0.02 Popt20 while CEDR reaches 0.90. "
        "System profiling (Fig. 6) confirms that CEDR's serialized model footprint (423.5 KB) is 12.3× smaller than "
        "Random Forest (5,192.9 KB), trading higher offline training time (4.26 s vs. 0.54 s per fold due to 5-fold "
        "inner OOF stacking) for sub-5 ms CPU inference."
    )
    add_caption(doc, "TABLE 7.", "5-seed multi-component ablation study of CEDR across Within-Project and Cross-Release regimes (1,080 frozen runs).")
    add_csv_table(doc, TAB_DIR / "table4_ablations.csv", highlight_token="CEDR_FixedAlpha1.0", font_size=7.4)
    add_figure(
        doc,
        FIG_DIR / "fig3_cross_release_heatmap.png",
        "FIGURE 4.",
        "Granular per-release effort-aware Popt20 across 20 chronological PROMISE-OOP shifts (10-seed means). Note Unsup. 1/LOC collapse on jedit-4.2_to_jedit-4.3 (0.01 vs. CEDR 0.28).",
    )
    add_figure(
        doc,
        FIG_DIR / "fig4_ablations_and_alpha.png",
        "FIGURE 5.",
        "Multi-seed CEDR component ablation impact on Popt20 (a) and sensitivity to effort-elasticity exponent α (b), showing peak performance at exact physical defect density α = 1.0.",
    )
    add_figure(
        doc,
        FIG_DIR / "fig5_efficiency_and_calibration.png",
        "FIGURE 6.",
        "Probability calibration error (a) and serialized deployment memory footprint in KB (b) on within-project NASA/PROMISE datasets.",
    )

    # Section VIII & IX
    add_section_heading(doc, "VIII. Limitations and Scope Boundaries")
    add_body_p(
        doc,
        f"Four scope boundaries qualify our findings: (1) because Bobade and Puri {c('bobade2025')} is paywalled "
        f"without public code, our audit reproduces its publicly specified 9-classifier PROMISE methodology rather "
        f"than proprietary table values; (2) all benchmarks use static tabular code metrics (McCabe/Halstead/CK) "
        f"without commit-level churn or deep AST representations; (3) under extreme cross-project LOPO shift, "
        f"ExactGBDT/LOC and Unsup. 1/LOC remain competitive on Popt20, motivating target-prior adaptation in future "
        f"work; and (4) latency and footprint numbers reflect an Apple M1 Pro desktop CPU and should not be "
        f"extrapolated to embedded microcontrollers."
    )

    add_section_heading(doc, "IX. Conclusion and Future Scope")
    add_body_p(
        doc,
        f"Auditing classical Weka-style SDP benchmarks {c('bobade2025')} demonstrates that duplicate/conflicting "
        f"PROMISE rows, pre-split leakage, accuracy-driven comparisons, and effort-blind probability ranking severely "
        f"distort software quality conclusions. Our leakage-free CEDR framework establishes a calibrated multi-regime "
        f"Pareto frontier—delivering unanimous 7/7 within-project Popt20 wins, 20/20 cross-release wins over Random "
        f"Forest and ExactGBDT (Holm p = 2.10×10⁻⁵), and a 12.3× smaller footprint than Random Forest—while "
        f"demonstrating empirically that fixed exact physical defect density (α = 1.0) provides a superior "
        f"zero-variance default for practical QA inspection. Future work will integrate target-prior shift "
        f"correction and commit-level Just-in-Time churn metrics."
    )

    # Statements & Acknowledgment
    add_section_heading(doc, "Statements and Declarations")
    add_body_p(doc, "All seven NASA/PROMISE datasets (OpenML) and 27 PROMISE-OOP multi-release CSVs (Tera-PROMISE archive), together with the complete CEDR codebase, frozen CSV manifests, and verification scripts, are archived in the companion repository with exact SHA-256 checksums.", bold_prefix="Availability of Data and Material: ")
    add_body_p(doc, "The authors declare no competing financial or non-financial interests.", bold_prefix="Competing Interests: ")
    add_body_p(doc, "[Insert author contribution statements prior to submission.]", bold_prefix="Author Contributions: ")
    add_body_p(doc, "In accordance with IEEE PSPB policy, AI-assisted engineering tools were used for code scaffolding, literature verification via OpenAlex, and manuscript formatting; all scientific claims, statistical tests, and experimental outputs were verified against executed runs by the authors.", bold_prefix="AI Assistance Disclosure: ")

    add_section_heading(doc, "Acknowledgment")
    add_body_p(doc, "[Insert funding and institutional acknowledgments prior to submission.]")

    # References
    add_section_heading(doc, "References")
    for i, k in enumerate(CITED_KEYS, 1):
        r = bib[k]
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.32)
        p.paragraph_format.first_line_indent = Inches(-0.32)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.08
        rn = p.add_run(f"[{i}] ")
        rn.bold = True
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(8.5)
        rn.font.color.rgb = IEEE_BLUE
        rt = p.add_run(f"{r['authors']}, \"{r['title']},\" ")
        rt.font.name = "Times New Roman"
        rt.font.size = Pt(8.5)
        rv = p.add_run(f"{r['venue']}")
        rv.italic = True
        rv.font.name = "Times New Roman"
        rv.font.size = Pt(8.5)
        rd = p.add_run(f", {int(r['year'])}, doi: {r['doi']}.")
        rd.font.name = "Times New Roman"
        rd.font.size = Pt(8.5)

    # Author Biographies
    add_section_heading(doc, "Author Biographies")
    add_body_p(doc, "[Insert brief IEEE biography: degree, affiliation, current research interests in machine learning, software engineering, and dependable software systems. ORCID: 0000-0000-0000-0000.]", bold_prefix="[AUTHOR NAME 1] ")
    add_body_p(doc, "[Insert brief IEEE biography: degree, affiliation, current research interests in empirical software engineering, software quality assurance, and statistical modeling. ORCID: 0000-0000-0000-0000.]", bold_prefix="[AUTHOR NAME 2] ")

    doc.save(OUT_DOCX)
    print(f"Successfully generated {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
