"""Turn the author's guides (ru-guide.md, en-guide.md) into Word files set entirely in Times New Roman 14.

    python paper/make_guides_docx.py            # writes paper/build/ru-guide.docx and en-guide.docx

Handles the Markdown the guides use: # and ## headings, paragraphs (a single newline is a line break),
**bold**, *italic*, `code`, pipe tables, "- " bullets and "1. " numbered items. Needs python-docx.
"""

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"
SIZE = Pt(14)
HERE = Path(__file__).resolve().parent
GUIDES = [("ru-guide.md", "ru-guide.docx", "ru-RU"), ("en-guide.md", "en-guide.docx", "en-GB")]


def set_font(rpr_owner, lang=None):
    """Point every script slot (Latin, Cyrillic, complex, East Asian) at Times New Roman and drop theme fonts."""
    rpr = rpr_owner.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for attr in list(fonts.attrib):
        if attr.endswith("Theme"):
            del fonts.attrib[attr]
    for slot in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(slot), FONT)
    for tag in ("w:sz", "w:szCs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            rpr.append(el)
        el.set(qn("w:val"), str(int(SIZE.pt * 2)))
    if lang:
        el = rpr.find(qn("w:lang"))
        if el is None:
            el = OxmlElement("w:lang")
            rpr.append(el)
        el.set(qn("w:val"), lang)


def style_document(doc, lang):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin, sec.right_margin = Cm(2.5), Cm(2.0)
    sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)

    # Document defaults, so nothing falls back to the template's theme font.
    rpr_default = doc.styles.element.find(qn("w:docDefaults")).find(qn("w:rPrDefault")).find(qn("w:rPr"))
    holder = type("Holder", (), {"get_or_add_rPr": lambda self: rpr_default})()
    set_font(holder, lang)

    for name in ("Normal", "Heading 1", "Heading 2", "List Bullet", "List Bullet 2", "List Number", "Table Grid"):
        st = doc.styles[name]
        st.font.name = FONT
        st.font.size = SIZE
        set_font(st.element, lang)
        if name.startswith("Heading"):
            st.font.bold = True
            st.font.italic = False
            st.font.color.rgb = RGBColor(0, 0, 0)
            st.paragraph_format.space_before = Pt(12)
            st.paragraph_format.space_after = Pt(6)
            st.paragraph_format.keep_with_next = True
    normal = doc.styles["Normal"].paragraph_format
    normal.space_after = Pt(6)
    normal.line_spacing = 1.15


INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*]+\*)")


def add_inline(par, text, bold=False):
    for part in INLINE.split(text):
        if not part:
            continue
        b, i, t = bold, False, part
        if part.startswith("**") and part.endswith("**"):
            b, t = True, part[2:-2]
        elif part.startswith("`") and part.endswith("`"):
            t = part[1:-1]
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            i, t = True, part[1:-1]
        run = par.add_run(t)
        run.bold = b or None
        run.italic = i or None
        run.font.name = FONT
        run.font.size = SIZE
        set_font(run._element)


def add_lines(par, lines):
    """Lines of one Markdown paragraph; a single newline becomes a line break."""
    for k, line in enumerate(lines):
        if k:
            run = par.add_run()
            run.font.name = FONT
            run.font.size = SIZE
            set_font(run._element)
            run.add_break()
        add_inline(par, line.strip())


def add_table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    header, body = cells[0], [r for r in cells[2:]]
    table = doc.add_table(rows=1 + len(body), cols=len(header))
    table.style = doc.styles["Table Grid"]
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [Cm(4.6), Cm(11.9)] if len(header) == 2 else None
    for r, row in enumerate([header] + body):
        for c, text in enumerate(row):
            cell = table.cell(r, c)
            if widths:
                cell.width = widths[c]
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            add_inline(par, text, bold=(r == 0))
    # Repeat the header row on each page.
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    hdr = OxmlElement("w:tblHeader")
    hdr.set(qn("w:val"), "true")
    tr_pr.append(hdr)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def convert(src, dst, lang):
    doc = Document()
    style_document(doc, lang)
    lines = src.read_text(encoding="utf-8").splitlines()
    i, para = 0, []

    def flush():
        if para:
            add_lines(doc.add_paragraph(), para)
            para.clear()

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            flush()
        elif line.startswith("# "):
            flush()
            h = doc.add_heading(level=1)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(h, line[2:].strip())
        elif line.startswith("## "):
            flush()
            add_inline(doc.add_heading(level=2), line[3:].strip())
        elif line.startswith("|"):
            flush()
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            add_table(doc, block)
            continue
        elif line.startswith("- "):
            flush()
            par = doc.add_paragraph(style="List Bullet")
            add_inline(par, line[2:].strip())
        elif line.startswith("  - "):  # a nested point
            flush()
            par = doc.add_paragraph(style="List Bullet 2")
            add_inline(par, line[4:].strip())
        elif re.match(r"\d+\. ", line):
            flush()
            num, text = line.split(". ", 1)
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Cm(0.9)
            par.paragraph_format.first_line_indent = Cm(-0.6)
            add_inline(par, f"{num}.\t{text.strip()}")
            par.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
        else:
            para.append(line)
        i += 1
    flush()

    props = doc.core_properties
    props.title = lines[0].lstrip("# ").strip()
    props.author = "Zhanibek Kassimov"
    props.comments = ""
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst)
    return dst


def check(path):
    """Every run and every style must resolve to Times New Roman 14; report anything else."""
    doc = Document(path)
    bad = []
    for par in doc.paragraphs + [p for t in doc.tables for row in t.rows for c in row.cells for p in c.paragraphs]:
        for run in par.runs:
            if run.text and (run.font.name != FONT or run.font.size != SIZE):
                bad.append(run.text[:40])
    return bad


def main():
    out = HERE / "build"
    for src, dst, lang in GUIDES:
        path = convert(HERE / src, out / dst, lang)
        bad = check(path)
        print(f"{path.relative_to(HERE.parent)}: {path.stat().st_size} bytes, runs not TNR 14: {len(bad)}")
        if bad:
            print("  ", bad[:5])
            sys.exit(1)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
