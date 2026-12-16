"""Generate publication-ready Word (.docx) documents for:
1. Two-column IEEE Conference Paper (IEEE_Paper_Personalised_Exercise_Recommendation.docx)
2. 12-Section RVCE Project Report Outline & Contents (Project_Report_Outline_AEC_EL.docx)
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
FIG_DIR = DOCS_DIR / "figures"
WORKSPACE_ROOT = ROOT.parent


def _set_columns(section, num_cols: int, space_twips: int = 360):
    sectPr = section._sectPr
    cols_list = sectPr.xpath("./w:cols")
    cols = cols_list[0] if cols_list else OxmlElement("w:cols")
    cols.set(qn("w:num"), str(num_cols))
    cols.set(qn("w:space"), str(space_twips))
    if not cols_list:
        sectPr.append(cols)


def _remove_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for b_name in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{b_name}")
        b.set(qn("w:val"), "none")
        borders.append(b)
    tblPr.append(borders)


def build_ieee_docx(out_path: Path):
    doc = Document()

    # Base style: Times New Roman 10pt
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.08

    sec0 = doc.sections[0]
    sec0.top_margin = Inches(0.75)
    sec0.bottom_margin = Inches(0.85)
    sec0.left_margin = Inches(0.65)
    sec0.right_margin = Inches(0.65)
    _set_columns(sec0, 1)

    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(10)
    r_t = p_title.add_run(
        "Personalised Exercise Recommendation Using Machine Learning:\n"
        "A Safe, Adaptive and Explainable Hybrid Approach"
    )
    r_t.font.name = "Times New Roman"
    r_t.font.size = Pt(20)
    r_t.bold = True

    # 3-Column Author Block
    authors = [
        ("P Sujith Kumar", "1RV25EC126", "psujithkumar.ec25@rvce.edu.in"),
        ("Pallavi M C", "1RV25EC127", "pallavimc.ec25@rvce.edu.in"),
        ("Pavan K", "1RV25EC128", "pavank.ec25@rvce.edu.in"),
    ]
    a_tbl = doc.add_table(rows=1, cols=3)
    a_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _remove_table_borders(a_tbl)
    for idx, (name, usn, email) in enumerate(authors):
        cell = a_tbl.rows[0].cells[idx]
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_n = p.add_run(name + "\n")
        r_n.bold = True
        r_n.font.size = Pt(11)
        r_aff = p.add_run("Dept. of Electronics & Communication\nRV College of Engineering, Bengaluru\n")
        r_aff.italic = True
        r_aff.font.size = Pt(9)
        r_id = p.add_run(f"{usn} • {email}")
        r_id.font.size = Pt(8.5)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # Switch to 2-column IEEE body
    sec_body = doc.add_section(WD_SECTION.CONTINUOUS)
    sec_body.top_margin = Inches(0.75)
    sec_body.bottom_margin = Inches(0.85)
    sec_body.left_margin = Inches(0.65)
    sec_body.right_margin = Inches(0.65)
    _set_columns(sec_body, 2, space_twips=320)

    def add_ieee_heading(roman_title: str):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(roman_title.upper())
        r.bold = True
        r.font.size = Pt(10)

    def add_ieee_subheading(letter_title: str):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(letter_title)
        r.italic = True
        r.font.size = Pt(10)

    def add_body(text: str):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Inches(0.15)
        p.add_run(text)
        return p

    # Abstract
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r_al = p_abs.add_run("Abstract—")
    r_al.bold = True
    r_al.italic = True
    r_al.font.size = Pt(9)
    r_at = p_abs.add_run(
        "Generic workout plans overlook individual differences in fitness level, goals, available equipment "
        "and injury history, which can reduce adherence and increase the risk of injury. Existing personalised "
        "recommenders based on collaborative filtering or deep learning typically need large interaction histories "
        "and offer little explanation for their suggestions, which limits their usefulness for new users and in "
        "health settings. This paper presents a lightweight, reproducible hybrid pipeline that recommends exercises "
        "tailored to the individual, constructs balanced weekly workout schedules, and adapts rankings online from "
        "explicit user feedback. A structured 32-exercise catalogue, described by muscle group, equipment, difficulty, "
        "exercise type and reviewed contraindication metadata, is paired with a simulated population of 500 users "
        "characterised by age, BMI, goal, fitness level, equipment access and injury constraints to address the "
        "cold-start problem. K-means clustering, with cluster count selected by silhouette score (K=2, 0.1246) and "
        "visualised through principal component analysis (PCA), groups users into interpretable personas. A mandatory "
        "rule-based safety filter removes unsuitable exercises before a content-based scorer ranks the remainder against "
        "each user's goals. A contextual multi-armed bandit (LinUCB) updates rankings from completion (+1.0), like (+0.5) "
        "and skip (-0.25) feedback, while an automated scheduler distributes top candidates across a 7-day workout split "
        "accompanied by plain-language explanations. Multi-seed evaluation (5 seeds, 30 held-out profiles, 10 rounds) "
        "achieves a 0.000 constraint-violation rate across all policies, Precision@5 of 0.879 ± 0.023, NDCG@5 of "
        "0.943 ± 0.005, and an 8.1% cumulative reward gain (6.27 ± 0.42 vs. 5.80 ± 0.39) over static ranking."
    )
    r_at.bold = True
    r_at.font.size = Pt(9)

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.space_after = Pt(8)
    r_kl = p_kw.add_run("Index Terms—")
    r_kl.bold = True
    r_kl.italic = True
    r_kl.font.size = Pt(9)
    r_kt = p_kw.add_run(
        "Exercise recommendation, personalised fitness, machine learning, K-means clustering, "
        "contextual bandit, LinUCB, explainable AI, cold-start problem."
    )
    r_kt.bold = True
    r_kt.font.size = Pt(9)

    # I. Introduction
    add_ieee_heading("I. Introduction")
    add_body(
        "Regular physical activity is essential for cardiovascular health, metabolic regulation, and musculoskeletal "
        "resilience. Nevertheless, dropout rates among self-guided exercisers using digital workout templates remain "
        "high. Generic workout plans fail to account for variation in baseline conditioning, training goals, available "
        "home or gym equipment, and joint-level movement restrictions [1]."
    )
    add_body(
        "Applying standard media or e-commerce recommenders to exercise guidance introduces three structural challenges: "
        "(1) cold-start dependency, as collaborative filtering and deep neural models require extensive prior logs [2]; "
        "(2) softening of hard safety constraints when latent-factor scores trade off physical contraindications against "
        "predicted popularity [3]; and (3) lack of human-readable explanations or online adaptation when a user skips or "
        "completes specific modalities [4]."
    )
    add_body(
        "To resolve these gaps without opaque deep networks or proprietary clinical records, we propose a modular hybrid "
        "recommender and 7-day weekly workout planner delivered as an open-source Streamlit web application. The system "
        "couples seeded synthetic cold-start clustering (K-means + Silhouette + PCA), a fail-closed rule-based safety "
        "gate, a transparent content prior, and a shared-parameter contextual LinUCB bandit [5] with automated weekly "
        "split generation and multi-seed ablation benchmarks."
    )

    # II. Related Work
    add_ieee_heading("II. Related Work")
    add_ieee_subheading("A. Health and Fitness Recommenders")
    add_body(
        "Domain-specific fitness recommenders range from wearable activity nudges to marathon training assistants [6], [7]. "
        "Rule-based systems enforce domain constraints reliably but remain static once configured, whereas neural "
        "collaborative filtering [8] requires large historical datasets and offers no formal feasibility guarantees."
    )
    add_ieee_subheading("B. Cold-Start Clustering, Contextual Bandits, and XAI")
    add_body(
        "Hybrid designs combine content-based priors with unsupervised K-means cohorts validated via silhouette scores [3], [9]. "
        "For sequential adaptation under partial feedback, LinUCB [5] provides closed-form ridge-regression updates and upper "
        "confidence bounds, which safety-constrained bandit frameworks restrict strictly to pre-certified feasible action sets [10]. "
        "Feature-grounded explanation templates [4] further ensure every recommendation is traceable to explicit user inputs."
    )

    # III. Proposed Methodology
    add_ieee_heading("III. Proposed Methodology")
    add_ieee_subheading("A. Profile and Catalogue Schema")
    add_body(
        "Each validated user profile is defined as u = (age, bmi, g_u, l_u, E_u, R_u), capturing age in [14, 90], BMI in "
        "[12.0, 60.0], primary goal g_u across five controlled categories (strength, muscle_gain, endurance, "
        "flexibility_mobility, general_fitness), ordinal fitness level l_u (beginner, intermediate, advanced), equipment "
        "set E_u (with bodyweight always implicitly available), and body-area restrictions R_u across eight joint tags "
        "plus 'none' and 'prefer_not_to_say'. The curated catalogue contains |E| = 32 reviewed exercises annotated with "
        "target muscles, required equipment Q_e, difficulty d_e, modality t_e, goal tags G_e, and contraindication tags C_e."
    )
    add_ieee_subheading("B. Simulated Population and K-Means Personas")
    add_body(
        "A seeded generator (seed = 42) synthesises N = 500 user profiles using documented conditional probabilities "
        "linking fitness level to goal preferences, equipment ownership, and a 25% restriction rate. Z-score scaled "
        "continuous attributes, one-hot categorical encodings, and multi-hot equipment indicators form X in R^(500x18). "
        "K-means searches K in {2..8} to maximise mean silhouette score, while 2D PCA projects X solely for cohort visualisation."
    )
    add_ieee_subheading("C. Mandatory Rule-Based Safety Gate")
    add_body(
        "Prior to scoring, an exercise e is admitted to the eligible pool E_elig(u) if and only if: (1) review_status is "
        "'reviewed' and C_e is non-empty; (2) Q_e is a subset of E_u U {bodyweight}; (3) (C_e \\ {none}) has empty "
        "intersection with R_u; and (4) if 'prefer_not_to_say' is selected, C_e = {none}. Excluded items are logged with "
        "machine-readable reason codes, and an assertion invariant re-verifies final ranked and scheduled outputs."
    )
    add_ieee_subheading("D. Content Prior, LinUCB Bandit, and Weekly Split Planner")
    add_body(
        "Each eligible exercise receives a normalised content prior S_content = 0.55*phi_goal + 0.35*phi_diff + 0.10*phi_pers. "
        "For online learning, user-cluster-exercise pairs map to a 28-dimensional context vector x_(u,e). Shared LinUCB "
        "parameters A_0 = I_28 and b_0 = 0 compute theta_t = A_(t-1)^(-1) b_(t-1) and priority U_t(u,e) = S_content + "
        "theta_t^T x + alpha * sqrt(x^T A_(t-1)^(-1) x) with alpha = 0.5. Feedback actions (completion = +1.0, like = +0.5, "
        "skip = -0.25) update A_t = A_(t-1) + x x^T and b_t = b_(t-1) + r_t x. Finally, a 7-day weekly workout planner "
        "distributes ranked candidates across D in [2, 6] training days and 7-D recovery days using goal-specific split "
        "themes, repetition decay, and level-calibrated sets/reps guidelines."
    )

    # IV. Experimental Setup
    add_ieee_heading("IV. Experimental Setup")
    add_body(
        "We evaluate across five seeds S = {42, 101, 202, 303, 404}. Per seed s, K-means fits on N_dev = 200 profiles and "
        "is tested on N_test = 30 disjoint held-out profiles (seed s + 1000) over T = 10 interaction rounds at K = 5. "
        "To prevent trivial circularity with S_content, synthetic relevance y(u,e) combines observable goal (+0.45) and "
        "difficulty (+0.25) alignment with an unobserved user-specific modality preference (+0.30). Top-1 feedback yields "
        "+1.0 (y >= 0.80), +0.5 (0.50 <= y < 0.80), or -0.25 (y < 0.50). We compare Random, Popularity, No Adaptation "
        "(content + persona only), No Clustering (content + LinUCB without cluster features), and Proposed Full Hybrid."
    )

    # V. Results and Discussion
    add_ieee_heading("V. Results and Discussion")
    add_body(
        "Silhouette search selected K* = 2 (score 0.1246; K=7 second at 0.1226), with 2D PCA capturing 40.16% of variance "
        "(PC1 = 20.19%, PC2 = 19.97%), separating an Intermediate General Fitness Cohort (age 22.6, BMI 25.3) from a "
        "Beginner Muscle Gain Cohort (age 37.3, BMI 23.1), as shown in Fig. 1."
    )

    fig1 = FIG_DIR / "fig1_silhouette_pca.png"
    if fig1.exists():
        p_f1 = doc.add_paragraph()
        p_f1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_f1.add_run().add_picture(str(fig1), width=Inches(3.25))
        p_c1 = doc.add_paragraph("Fig. 1. Silhouette selection curve and 2D PCA persona projection (N=500).")
        p_c1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_c1.runs[0].font.size = Pt(8.5)

    p_tcap = doc.add_paragraph("TABLE I\nMULTI-SEED BENCHMARK RESULTS (5 SEEDS × 30 USERS, 10 ROUNDS)")
    p_tcap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_tcap.runs[0].bold = True
    p_tcap.runs[0].font.size = Pt(8.5)

    rows_data = [
        ("Method", "Prec@5", "NDCG@5", "Viol.", "Reward"),
        ("Random", "0.447±.039", "0.564±.021", "0.000", "1.22±.30"),
        ("Popularity", "0.565±.074", "0.658±.041", "0.000", "2.02±.65"),
        ("No Adapt.", "0.911±.030", "0.962±.008", "0.000", "5.80±.39"),
        ("No Cluster.", "0.882±.023", "0.948±.006", "0.000", "6.30±.42"),
        ("Full Hybrid", "0.879±.023", "0.943±.005", "0.000", "6.27±.42"),
    ]
    tbl = doc.add_table(rows=len(rows_data), cols=5)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r_i, r_vals in enumerate(rows_data):
        for c_i, val in enumerate(r_vals):
            cell = tbl.rows[r_i].cells[c_i]
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_i > 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(val)
            run.font.size = Pt(8)
            if r_i in (0, len(rows_data) - 1):
                run.bold = True

    doc.add_paragraph().paragraph_format.space_after = Pt(3)

    fig2 = FIG_DIR / "fig2_cumulative_reward.png"
    if fig2.exists():
        p_f2 = doc.add_paragraph()
        p_f2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_f2.add_run().add_picture(str(fig2), width=Inches(3.25))
        p_c2 = doc.add_paragraph("Fig. 2. 10-round cumulative reward trajectories (Mean ± 1 SD across 5 seeds).")
        p_c2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_c2.runs[0].font.size = Pt(8.5)

    add_body(
        "Table I and Fig. 2 highlight four key insights. First, every method maintained a strict 0.000 constraint-violation "
        "rate across all 1,500 user-round steps per policy, verified by 30 automated pytest tests. Second, content-informed "
        "priors more than doubled Precision@5 over Random (0.879 vs. 0.447) and raised NDCG@5 by +43.3% over Popularity. "
        "Third, while static No Adaptation holds slightly higher top-5 Precision@5 (0.911) because it never explores, its "
        "cumulative reward stalls at 5.80 ± 0.39 when top-1 items miss unobserved user modality tastes; LinUCB variants "
        "learn preferred modalities within 2-3 rounds, boosting cumulative reward by +8.1% (6.27 ± 0.42 for Full Hybrid; "
        "6.30 ± 0.42 for No Clustering). Fourth, because synthetic modality tastes vary individually rather than by cluster, "
        "clustering contributes primarily to cohort interpretability in offline tests, motivating real-user cohort trials."
    )

    # VI. Limitations & VII. Conclusion
    add_ieee_heading("VI. Responsible AI & Limitations")
    add_body(
        "This prototype is an educational ML demonstration and not medical advice or clinical rehabilitation. Heuristic "
        "body-area tags cannot replace clinical diagnosis, and evaluation reflects synthetic distributions. Future work "
        "will pursue IRB-approved usability trials with certified coaches and real exercisers."
    )

    add_ieee_heading("VII. Conclusion")
    add_body(
        "Integrating K-means persona clustering, mandatory rule-based safety gates, transparent content scoring, contextual "
        "LinUCB adaptation, and automated 7-day weekly workout scheduling delivers a reproducible, zero-violation personalised "
        "exercise recommender in a lightweight Streamlit application."
    )

    add_ieee_heading("References")
    refs = [
        "[1] American College of Sports Medicine, ACSM's Guidelines for Exercise Testing and Prescription, 11th ed. Wolters Kluwer, 2021.",
        "[2] F. Ricci, L. Rokach, and B. Shapira, 'Recommender systems: Introduction and challenges,' in Recommender Systems Handbook, 2nd ed. Springer, 2015, pp. 1-34.",
        "[3] R. Burke, 'Hybrid recommender systems: Survey and experiments,' User Model. User-Adapt. Interact., vol. 12, no. 4, pp. 331-370, 2002.",
        "[4] Y. Zhang and X. Chen, 'Explainable recommendation: A survey and new perspectives,' Found. Trends Inf. Retr., vol. 14, no. 1, pp. 1-101, 2020.",
        "[5] L. Li, W. Chu, J. Langford, and R. E. Schapire, 'A contextual-bandit approach to personalized news article recommendation,' in Proc. WWW, 2010, pp. 661-670.",
        "[6] H. Schafer et al., 'Towards health (aware) recommender systems,' in Proc. Int. Conf. Digital Health, 2017, pp. 157-161.",
        "[7] B. Smyth et al., 'Recommendations for marathon runners,' User Model. User-Adapt. Interact., vol. 32, pp. 787-838, 2022.",
        "[8] X. He et al., 'Neural collaborative filtering,' in Proc. WWW, 2017, pp. 173-182.",
        "[9] P. J. Rousseeuw, 'Silhouettes: A graphical aid to the interpretation and validation of cluster analysis,' J. Comput. Appl. Math., vol. 20, pp. 53-65, 1987.",
        "[10] S. Amani, M. Alizadeh, and C. Thrampoulidis, 'Linear stochastic bandits under safety constraints,' in Proc. NeurIPS, vol. 32, 2019, pp. 9256-9266.",
    ]
    for ref in refs:
        pr = doc.add_paragraph()
        pr.paragraph_format.left_indent = Inches(0.18)
        pr.paragraph_format.first_line_indent = Inches(-0.18)
        pr.paragraph_format.space_after = Pt(2)
        rr = pr.add_run(ref)
        rr.font.size = Pt(8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def _add_formatted_runs(p, text: str):
    # Render **bold** and `code` cleanly
    tokens = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
        else:
            p.add_run(tok)


def build_report_docx(md_path: Path, out_path: Path):
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(5)

    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)

    # Cover Header Banner
    p_col = doc.add_paragraph()
    p_col.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_c = p_col.add_run("RV COLLEGE OF ENGINEERING, BENGALURU\nDepartment of Electronics and Communication Engineering\n")
    r_c.bold = True
    r_c.font.size = Pt(13)
    r_c.font.color.rgb = RGBColor(30, 58, 138)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    in_code = False
    code_buf: list[str] = []
    table_buf: list[list[str]] = []

    def flush_table():
        nonlocal table_buf
        if not table_buf:
            return
        cols = max(len(r) for r in table_buf)
        tbl = doc.add_table(rows=len(table_buf), cols=cols)
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for r_i, row in enumerate(table_buf):
            for c_i in range(cols):
                val = row[c_i] if c_i < len(row) else ""
                cell = tbl.rows[r_i].cells[c_i]
                cp = cell.paragraphs[0]
                _add_formatted_runs(cp, val)
                for run in cp.runs:
                    run.font.size = Pt(9.5)
                    if r_i == 0:
                        run.bold = True
        doc.add_paragraph()
        table_buf = []

    for raw in lines:
        line = raw.rstrip()

        if line.startswith("```"):
            flush_table()
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                p_code = doc.add_paragraph()
                p_code.paragraph_format.left_indent = Inches(0.2)
                r_cd = p_code.add_run("\n".join(code_buf))
                r_cd.font.name = "Consolas"
                r_cd.font.size = Pt(8.5)
            continue

        if in_code:
            code_buf.append(line)
            continue

        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set(":- ") for c in cells):
                continue
            table_buf.append(cells)
            continue
        else:
            flush_table()

        if not line or line == "---":
            continue

        if line.startswith("# "):
            h = doc.add_heading(line[2:].strip(), level=0)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith("## "):
            title_txt = line[3:].strip()
            doc.add_heading(title_txt, level=1)
            if title_txt.startswith("11. Visuals"):
                for fig_name, cap in [
                    ("fig1_silhouette_pca.png", "Figure 1: Silhouette Score Curve and 2D PCA Persona Projection (N=500)."),
                    ("fig2_cumulative_reward.png", "Figure 2: Multi-Seed Cumulative Adaptation Reward Trajectory (5 Seeds, Mean ± 1 SD)."),
                    ("fig3_metrics_bar.png", "Figure 3: Precision@5 and NDCG@5 Comparison Across Baselines and Ablations."),
                ]:
                    fp = FIG_DIR / fig_name
                    if fp.exists():
                        pf = doc.add_paragraph()
                        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        pf.add_run().add_picture(str(fp), width=Inches(5.6))
                        pc = doc.add_paragraph(cap)
                        pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        pc.runs[0].italic = True
                        pc.runs[0].font.size = Pt(9.5)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
        elif line.startswith("#### "):
            doc.add_heading(line[5:].strip(), level=3)
        elif line.startswith("  - ") or line.startswith("   - "):
            p = doc.add_paragraph(style="List Bullet 2")
            _add_formatted_runs(p, line.lstrip()[2:].strip())
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            _add_formatted_runs(p, line[2:].strip())
        elif re.match(r"^\d+\.\s+", line):
            cleaned = re.sub(r"^\d+\.\s+", "", line)
            p = doc.add_paragraph(style="List Number")
            _add_formatted_runs(p, cleaned)
        else:
            p = doc.add_paragraph()
            _add_formatted_runs(p, line)

    flush_table()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


if __name__ == "__main__":
    ieee_doc = DOCS_DIR / "IEEE_Paper_Personalised_Exercise_Recommendation.docx"
    report_doc = DOCS_DIR / "Project_Report_Outline_AEC_EL.docx"

    build_ieee_docx(ieee_doc)
    build_report_docx(DOCS_DIR / "Project_Report_Outline.md", report_doc)

    # Copy both .docx deliverables to top-level AEC EL workspace folder for immediate access
    shutil.copy2(ieee_doc, WORKSPACE_ROOT / ieee_doc.name)
    shutil.copy2(report_doc, WORKSPACE_ROOT / report_doc.name)
    print("Generated:", ieee_doc, "and", report_doc)
