"""Generate publication-ready Word (.docx) documents for:
1. Full Elaborated Two-Column IEEE Conference Paper (IEEE_Paper_Personalised_Exercise_Recommendation.docx)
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


def _set_columns(section, num_cols: int, space_twips: int = 340):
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


def _set_ieee_table_borders(table):
    """Top, header-bottom, and bottom horizontal rules (classic IEEE table style)."""
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for b_name, val, sz in [
        ("top", "single", "8"),
        ("bottom", "single", "8"),
        ("insideH", "single", "4"),
        ("left", "none", "0"),
        ("right", "none", "0"),
        ("insideV", "none", "0"),
    ]:
        b = OxmlElement(f"w:{b_name}")
        b.set(qn("w:val"), val)
        if sz != "0":
            b.set(qn("w:sz"), sz)
            b.set(qn("w:color"), "1E293B")
        borders.append(b)
    tblPr.append(borders)


LATEX_SUBS = [
    (r"\\text\{([^}]*)\}", r"\1"),
    (r"\\texttt\{([^}]*)\}", r"\1"),
    (r"\\mathbb\{I\}", "I"),
    (r"\\mathbb\{R\}", "R"),
    (r"\\mathcal\{([A-Z])\}", r"\1"),
    (r"\\mathbf\{1\}", "1"),
    (r"\\mathbf\{0\}", "0"),
    (r"\\hat\{\\theta\}", "θ̂"),
    (r"\\hat\{g\}", "ĝ"),
    (r"\\hat\{\\ell\}", "ℓ̂"),
    (r"\\theta", "θ"),
    (r"\\alpha", "α"),
    (r"\\lambda", "λ"),
    (r"\\phi", "φ"),
    (r"\\psi", "ψ"),
    (r"\\Delta", "Δ"),
    (r"\\ell", "ℓ"),
    (r"\\varnothing", "∅"),
    (r"\\emptyset", "∅"),
    (r"\\subseteq", "⊆"),
    (r"\\cup", "∪"),
    (r"\\cap", "∩"),
    (r"\\setminus", r"\\"),
    (r"\\implies", "⇒"),
    (r"\\Rightarrow", "⇒"),
    (r"\\wedge", "∧"),
    (r"\\neq", "≠"),
    (r"\\ge", "≥"),
    (r"\\le", "≤"),
    (r"\\approx", "≈"),
    (r"\\pm", "±"),
    (r"\\times", "×"),
    (r"\\dots", "..."),
    (r"\\top", "ᵀ"),
    (r"\\sqrt", "√"),
    (r"\\arg\\max", "argmax"),
    (r"\\max", "max"),
    (r"\\sum", "∑"),
    (r"\\in", "∈"),
    (r"\\notin", "∉"),
    (r"\\;", " "),
    (r"\\,", " "),
    (r"\\!", ""),
    (r"\\big", ""),
    (r"\\quad", "  "),
    (r"\\qquad", "    "),
    (r"\\_", "_"),
]


def _clean_math(expr: str) -> str:
    s = expr.strip()
    # Convert simple \frac{a}{b} -> (a) / (b)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
    for pat, rep in LATEX_SUBS:
        s = re.sub(pat, rep, s)
    s = re.sub(r"\\begin\{[a-z]+\}|\\end\{[a-z]+\}", "", s)
    s = s.replace("&", " ").replace("\\\\", "\n")
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def _clean_inline(text: str) -> str:
    text = text.replace("<br>", "; ")
    def _repl(m):
        return _clean_math(m.group(1))
    return re.sub(r"\$([^$]+)\$", _repl, text)


def _add_ieee_runs(p, text: str, base_size: float = 10.0, force_bold: bool = False, force_italic: bool = False):
    text = _clean_inline(text)
    tokens = re.split(r"(\*\*.*?\*\*|\*[^*]+?\*|`[^`]+?`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
            r.italic = force_italic
            r.font.size = Pt(base_size)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
            r.bold = force_bold
            r.font.size = Pt(base_size)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.bold = force_bold
            r.font.size = Pt(max(8.0, base_size - 1.0))
        else:
            r = p.add_run(tok)
            r.bold = force_bold
            r.italic = force_italic
            r.font.size = Pt(base_size)


def build_ieee_docx(md_path: Path, out_path: Path):
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(3.5)
    normal.paragraph_format.line_spacing = 1.06

    sec0 = doc.sections[0]
    sec0.top_margin = Inches(0.7)
    sec0.bottom_margin = Inches(0.8)
    sec0.left_margin = Inches(0.62)
    sec0.right_margin = Inches(0.62)
    _set_columns(sec0, 1)

    # Single-column IEEE Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(10)
    r_t = p_title.add_run(
        "Personalised Exercise Recommendation Using Machine Learning: "
        "A Safe, Adaptive and Explainable Hybrid Approach"
    )
    r_t.font.name = "Times New Roman"
    r_t.font.size = Pt(20)
    r_t.bold = True

    # 3-Column Author Block using distinct paragraphs so copy/paste keeps clean whitespace
    authors = [
        ("P Sujith Kumar", "Dept. of Electronics & Communication", "RV College of Engineering, Bengaluru", "1RV25EC126 • psujithkumar.ec25@rvce.edu.in"),
        ("Pallavi M C", "Dept. of Electronics & Communication", "RV College of Engineering, Bengaluru", "1RV25EC127 • pallavimc.ec25@rvce.edu.in"),
        ("Pavan K", "Dept. of Electronics & Communication", "RV College of Engineering, Bengaluru", "1RV25EC128 • pavank.ec25@rvce.edu.in"),
    ]
    a_tbl = doc.add_table(rows=1, cols=3)
    a_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _remove_table_borders(a_tbl)
    for idx, (name, dept, org, id_line) in enumerate(authors):
        cell = a_tbl.rows[0].cells[idx]
        p0 = cell.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.paragraph_format.space_after = Pt(1)
        rn = p0.add_run(name)
        rn.bold = True
        rn.font.size = Pt(11)

        for line_txt, is_ital, fsz in [(dept, True, 9), (org, True, 9), (id_line, False, 8.5)]:
            pl = cell.add_paragraph()
            pl.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pl.paragraph_format.space_after = Pt(1)
            rl = pl.add_run(line_txt)
            rl.italic = is_ital
            rl.font.size = Pt(fsz)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # Continuous two-column IEEE body
    sec_body = doc.add_section(WD_SECTION.CONTINUOUS)
    sec_body.top_margin = Inches(0.7)
    sec_body.bottom_margin = Inches(0.8)
    sec_body.left_margin = Inches(0.62)
    sec_body.right_margin = Inches(0.62)
    _set_columns(sec_body, 2, space_twips=300)

    lines = md_path.read_text(encoding="utf-8").splitlines()

    section_mode = "preamble"
    in_math = False
    math_buf: list[str] = []
    eq_num = 0
    table_buf: list[list[str]] = []

    def flush_ieee_table():
        nonlocal table_buf
        if not table_buf:
            return
        cols = max(len(r) for r in table_buf)
        tbl = doc.add_table(rows=len(table_buf), cols=cols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_ieee_table_borders(tbl)
        for r_i, row in enumerate(table_buf):
            for c_i in range(cols):
                val = row[c_i] if c_i < len(row) else ""
                cell = tbl.rows[r_i].cells[c_i]
                cp = cell.paragraphs[0]
                cp.paragraph_format.space_after = Pt(2)
                cp.paragraph_format.line_spacing = 1.02
                cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
                _add_ieee_runs(cp, val, base_size=8.0, force_bold=(r_i == 0))
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(3)
        table_buf = []

    i = 0
    while i < len(lines):
        raw = lines[i].rstrip()
        i += 1

        # Display math block $$ ... $$
        if raw.strip().startswith("$$"):
            flush_ieee_table()
            stripped = raw.strip()
            if stripped.endswith("$$") and len(stripped) > 4:
                eq_num += 1
                eq_txt = _clean_math(stripped[2:-2])
                pe = doc.add_paragraph()
                pe.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pe.paragraph_format.space_before = Pt(3)
                pe.paragraph_format.space_after = Pt(3)
                re_run = pe.add_run(f"{eq_txt}    ({eq_num})")
                re_run.italic = True
                re_run.font.size = Pt(9.2)
                continue
            if not in_math:
                in_math = True
                math_buf = [stripped[2:]]
            else:
                in_math = False
                eq_num += 1
                eq_txt = _clean_math("\n".join(math_buf))
                pe = doc.add_paragraph()
                pe.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pe.paragraph_format.space_before = Pt(3)
                pe.paragraph_format.space_after = Pt(3)
                re_run = pe.add_run(f"{eq_txt}    ({eq_num})")
                re_run.italic = True
                re_run.font.size = Pt(9.0)
            continue

        if in_math:
            if raw.strip().endswith("$$"):
                math_buf.append(raw.strip()[:-2])
                in_math = False
                eq_num += 1
                eq_txt = _clean_math("\n".join(math_buf))
                pe = doc.add_paragraph()
                pe.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pe.paragraph_format.space_before = Pt(3)
                pe.paragraph_format.space_after = Pt(3)
                re_run = pe.add_run(f"{eq_txt}    ({eq_num})")
                re_run.italic = True
                re_run.font.size = Pt(9.0)
            else:
                math_buf.append(raw)
            continue

        # Markdown table rows
        if raw.startswith("|") and raw.endswith("|"):
            cells = [c.strip() for c in raw.strip("|").split("|")]
            if all(set(c) <= set(":- ") for c in cells):
                continue
            table_buf.append(cells)
            continue
        else:
            flush_ieee_table()

        if not raw or raw == "---" or raw.startswith("# "):
            continue

        # Skip preamble author lines already rendered in header block
        if section_mode == "preamble" and not raw.startswith("## "):
            continue

        if raw.startswith("## "):
            sec_title = raw[3:].strip()
            if sec_title.lower() == "abstract":
                section_mode = "abstract"
            elif sec_title.lower() == "references":
                section_mode = "references"
                ph = doc.add_paragraph()
                ph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ph.paragraph_format.space_before = Pt(8)
                ph.paragraph_format.space_after = Pt(3)
                rh = ph.add_run("REFERENCES")
                rh.bold = True
                rh.font.size = Pt(10)
            else:
                section_mode = "body"
                ph = doc.add_paragraph()
                ph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ph.paragraph_format.space_before = Pt(8)
                ph.paragraph_format.space_after = Pt(3)
                rh = ph.add_run(sec_title.upper())
                rh.bold = True
                rh.font.size = Pt(10)
            continue

        if raw.startswith("### "):
            sub_title = _clean_inline(raw[4:].strip())
            ps = doc.add_paragraph()
            ps.paragraph_format.space_before = Pt(5)
            ps.paragraph_format.space_after = Pt(2)
            rs = ps.add_run(sub_title)
            rs.italic = True
            rs.font.size = Pt(10)
            continue

        # Image embed ![alt](figures/...)
        img_m = re.match(r"^!\[.*?\]\((.*?)\)", raw)
        if img_m:
            rel_img = img_m.group(1)
            img_path = DOCS_DIR / rel_img
            if img_path.exists():
                pf = doc.add_paragraph()
                pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pf.paragraph_format.space_before = Pt(4)
                pf.paragraph_format.space_after = Pt(2)
                pf.add_run().add_picture(str(img_path), width=Inches(3.22))
            continue

        # Figure caption line *Fig. X. ...*
        if raw.startswith("*Fig.") and raw.endswith("*"):
            pc = doc.add_paragraph()
            pc.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pc.paragraph_format.space_after = Pt(5)
            _add_ieee_runs(pc, raw[1:-1], base_size=8.5)
            continue

        # Table caption line **TABLE X: ...**
        if raw.startswith("**TABLE "):
            pt = doc.add_paragraph()
            pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pt.paragraph_format.space_before = Pt(5)
            pt.paragraph_format.space_after = Pt(2)
            _add_ieee_runs(pt, raw.strip("*"), base_size=8.5, force_bold=True)
            continue

        if section_mode == "abstract":
            if raw.startswith("**Index Terms"):
                pk = doc.add_paragraph()
                pk.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pk.paragraph_format.space_after = Pt(6)
                rk1 = pk.add_run("Index Terms—")
                rk1.bold = True
                rk1.italic = True
                rk1.font.size = Pt(9)
                kw_body = re.sub(r"^\*\*Index Terms—?\*\*\s*", "", raw)
                _add_ieee_runs(pk, kw_body, base_size=9.0, force_bold=True)
            else:
                pa = doc.add_paragraph()
                pa.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pa.paragraph_format.space_after = Pt(4)
                ra1 = pa.add_run("Abstract—")
                ra1.bold = True
                ra1.italic = True
                ra1.font.size = Pt(9)
                _add_ieee_runs(pa, raw, base_size=9.0, force_bold=True)
            continue

        if section_mode == "references":
            pr = doc.add_paragraph()
            pr.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pr.paragraph_format.left_indent = Inches(0.22)
            pr.paragraph_format.first_line_indent = Inches(-0.22)
            pr.paragraph_format.space_after = Pt(2)
            _add_ieee_runs(pr, raw.strip(), base_size=8.5)
            continue

        # Numbered or bulleted list items in body
        if raw.startswith("- "):
            pb = doc.add_paragraph()
            pb.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pb.paragraph_format.left_indent = Inches(0.16)
            pb.paragraph_format.first_line_indent = Inches(-0.10)
            pb.paragraph_format.space_after = Pt(2.5)
            pb.add_run("• ").font.size = Pt(9.5)
            _add_ieee_runs(pb, raw[2:].strip(), base_size=9.5)
            continue

        num_m = re.match(r"^(\d+\.)\s+(.*)", raw)
        if num_m:
            pn = doc.add_paragraph()
            pn.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pn.paragraph_format.left_indent = Inches(0.18)
            pn.paragraph_format.first_line_indent = Inches(-0.18)
            pn.paragraph_format.space_after = Pt(2.5)
            rn = pn.add_run(num_m.group(1) + " ")
            rn.font.size = Pt(9.5)
            _add_ieee_runs(pn, num_m.group(2).strip(), base_size=9.5)
            continue

        # Standard IEEE body paragraph
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Inches(0.14)
        _add_ieee_runs(p, raw, base_size=10.0)

    flush_ieee_table()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def _add_formatted_runs(p, text: str):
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
                    ("fig0_architecture.png", "Figure 0: End-to-End Hybrid System Architecture Diagram."),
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

    build_ieee_docx(DOCS_DIR / "IEEE_Paper.md", ieee_doc)
    build_report_docx(DOCS_DIR / "Project_Report_Outline.md", report_doc)

    shutil.copy2(ieee_doc, WORKSPACE_ROOT / ieee_doc.name)
    shutil.copy2(report_doc, WORKSPACE_ROOT / report_doc.name)
    print("Generated:", ieee_doc, "and", report_doc)
