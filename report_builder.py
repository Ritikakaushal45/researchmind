import re
from datetime import date
from io import BytesIO

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

FONT = "Times New Roman"
ACCENT = RGBColor(0x1E, 0x3A, 0x8A)


def clean_text(text: str) -> str:
    """Strip markdown and decorative symbols so only plain text remains."""
    text = (text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"')
                .replace("\u201d", '"').replace("\u2013", "-").replace("\u2014", "-"))
    text = re.sub(r"[*_#`~>|^\u2022]", "", text)
    text = re.sub(r"[^\x20-\x7E\n]", "", text)
    lines = [re.sub(r"[ \t]{2,}", " ", re.sub(r"^\s*[-+]\s+", "", l)).strip() for l in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def build_references(sources: list[dict]) -> list[str]:
    return [f"[{i}] {clean_text(s['title'])}. Available at: {s['url']}" for i, s in enumerate(sources, 1)]


def _set_cols(section, num, space=420, sep=False):
    sect_pr = section._sectPr
    for old in sect_pr.findall(qn("w:cols")):
        sect_pr.remove(old)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(num)); cols.set(qn("w:space"), str(space))
    if sep and num > 1:
        cols.set(qn("w:sep"), "1")
    sect_pr.append(cols)


def _landscape(section):
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = Inches(11), Inches(8.5)
    section.top_margin = section.bottom_margin = Inches(0.6)
    section.left_margin = section.right_margin = Inches(0.7)


def _fmt(par, size, bold=False, color=None, align=None, after=4, before=0, italic=False):
    for run in par.runs:
        run.font.name, run.font.size, run.font.bold, run.font.italic = FONT, Pt(size), bold, italic
        run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        if color is not None:
            run.font.color.rgb = color
    pf = par.paragraph_format
    pf.space_after, pf.space_before, pf.line_spacing = Pt(after), Pt(before), 1.05
    if align is not None:
        par.alignment = align


def _bottom_border(par, color="1E3A8A", size=8):
    p_pr = par._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", str(size)), ("space", "1"), ("color", color)):
        b.set(qn(f"w:{k}"), v)
    borders.append(b); p_pr.append(borders)


def _page_number_footer(section):
    par = section.footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.add_run("Page ")
    fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r"); t = OxmlElement("w:t"); t.text = "1"
    r.append(t); fld.append(r); par._p.append(fld)
    for run in par.runs:
        run.font.name, run.font.size = FONT, Pt(9)


def _add_hyperlink(par, url: str, size: float):
    r_id = par.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                              is_external=True)
    link = OxmlElement("w:hyperlink"); link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts"); fonts.set(qn("w:ascii"), FONT); fonts.set(qn("w:hAnsi"), FONT)
    color = OxmlElement("w:color"); color.set(qn("w:val"), "1D4ED8")
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), str(int(size * 2)))
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single")
    for el in (fonts, color, sz, u):
        rpr.append(el)
    run.append(rpr)
    t = OxmlElement("w:t"); t.text = url; run.append(t)
    link.append(run); par._p.append(link)


def create_word_report(title: str, sections: list[dict], sources: list[dict], metrics: dict | None = None) -> bytes:
    """Landscape two-column Word report. Any length. References always included, with clickable links."""
    doc = Document()
    doc.styles["Normal"].font.name = FONT
    doc.styles["Normal"].font.size = Pt(10.5)

    first = doc.sections[0]
    _landscape(first); _set_cols(first, 1)

    t = doc.add_paragraph(clean_text(title))
    _fmt(t, 18, bold=True, color=ACCENT, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    sub = doc.add_paragraph(f"ResearchMind AI Research Report  |  {date.today().strftime('%d %B %Y')}")
    _fmt(sub, 9.5, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
    _bottom_border(sub)

    body = doc.add_section(WD_SECTION.CONTINUOUS)
    _landscape(body); _set_cols(body, 2, sep=True); _page_number_footer(body)

    for sec in sections:
        h = doc.add_paragraph(sec["heading"])
        _fmt(h, 12, bold=True, color=ACCENT, after=2, before=8)
        h.paragraph_format.keep_with_next = True
        paras = sec.get("paragraphs") or re.split(r"\n\s*\n|\n", sec.get("text", ""))
        for para in paras:
            para = clean_text(para)
            if para:
                p = doc.add_paragraph(para)
                _fmt(p, 10.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=5)

    h = doc.add_paragraph("References")
    _fmt(h, 12, bold=True, color=ACCENT, after=2, before=10)
    h.paragraph_format.keep_with_next = True
    for i, s in enumerate(sources, start=1):
        p = doc.add_paragraph(f"[{i}] {clean_text(s['title'])}. Available at: ")
        _fmt(p, 9, align=WD_ALIGN_PARAGRAPH.LEFT, after=2)
        _add_hyperlink(p, s["url"], 9)

    if metrics:
        n = doc.add_paragraph(
            f"Evidence check: {metrics.get('support_rate', 0)}% of sentences were supported by the retrieved "
            f"sources and {metrics.get('citation_coverage', 0)}% of paragraphs contain citations. "
            f"Average source credibility score: {metrics.get('avg_source_score', 0)} out of 100.")
        _fmt(n, 9, italic=True, after=2, before=6)

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()
