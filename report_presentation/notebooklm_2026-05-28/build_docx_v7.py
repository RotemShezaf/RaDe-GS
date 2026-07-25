#!/usr/bin/env python3
"""Convert seventh_version_report.md to DOCX (python-docx, no pandoc).

Extends build_docx.py with IMAGE support: `![alt](path)` lines are embedded
(scaled to fit the page) and whole-line *italic* figure captions are centered.
Handles headings, bold/italic/code/links inline, GFM tables, bullet/numbered
lists, blockquotes, and fenced code.
"""
import re
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from PIL import Image

BASE = Path('/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28')
MD = BASE / 'seventh_version_report.md'
OUT = BASE / 'seventh_version_report.docx'

MAX_W_IN = 6.3   # printable width with 1in margins
MAX_H_IN = 7.2

INLINE_RE = re.compile(
    r'(\*\*([^*\n]+)\*\*)'          # bold
    r'|(\*([^*\n]+)\*)'             # italic
    r'|(`([^`\n]+)`)'               # code
    r'|(\[([^\]]+)\]\(([^)]+)\))'   # link
)

IMG_RE = re.compile(r'^!\[([^\]]*)\]\(([^)]+)\)\s*$')
CAPTION_RE = re.compile(r'^\*[^*].*\*$')


def add_inline(p, text):
    last = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > last:
            p.add_run(text[last:m.start()])
        if m.group(1):
            r = p.add_run(m.group(2)); r.bold = True
        elif m.group(3):
            r = p.add_run(m.group(4)); r.italic = True
        elif m.group(5):
            r = p.add_run(m.group(6)); r.font.name = 'Consolas'; r.font.size = Pt(10)
        elif m.group(7):
            r = p.add_run(m.group(8)); r.font.color.rgb = RGBColor(0x1A, 0x4D, 0x99); r.font.underline = True
        last = m.end()
    if last < len(text):
        p.add_run(text[last:])


def add_image(doc, path):
    fp = (BASE / path).resolve()
    if not fp.exists():
        p = doc.add_paragraph(); r = p.add_run(f'[missing image: {path}]'); r.italic = True
        return
    try:
        w_px, h_px = Image.open(fp).size
        ar = w_px / h_px
        w_in = MAX_W_IN
        h_in = w_in / ar
        if h_in > MAX_H_IN:
            h_in = MAX_H_IN; w_in = h_in * ar
    except Exception:
        w_in = MAX_W_IN; h_in = None
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(fp), width=Inches(w_in))


def main():
    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(1.0)
        s.top_margin = s.bottom_margin = Inches(0.9)
    normal = doc.styles['Normal']
    normal.font.name = 'Calibri'; normal.font.size = Pt(11)

    lines = MD.read_text().splitlines()
    i = 0
    in_code = False
    while i < len(lines):
        line = lines[i]

        if line.startswith('```'):
            in_code = not in_code; i += 1; continue
        if in_code:
            p = doc.add_paragraph(); r = p.add_run(line)
            r.font.name = 'Consolas'; r.font.size = Pt(9)
            i += 1; continue

        # image
        m = IMG_RE.match(line)
        if m:
            add_image(doc, m.group(2)); i += 1; continue

        # whole-line italic caption -> centered small italic
        if CAPTION_RE.match(line.strip()):
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(line.strip().strip('*')); r.italic = True; r.font.size = Pt(9)
            i += 1; continue

        if line.startswith('# '):
            doc.add_heading(line[2:].strip(), level=0); i += 1; continue
        if line.startswith('## '):
            doc.add_heading(line[3:].strip(), level=1); i += 1; continue
        if line.startswith('### '):
            doc.add_heading(line[4:].strip(), level=2); i += 1; continue
        if line.startswith('#### '):
            doc.add_heading(line[5:].strip(), level=3); i += 1; continue

        # GFM table
        if line.startswith('| ') and i + 1 < len(lines) and re.match(r'^\|[-:\s|]+\|$', lines[i + 1]):
            tbl_lines = [line]; i += 2
            while i < len(lines) and lines[i].startswith('|'):
                tbl_lines.append(lines[i]); i += 1
            header = [c.strip() for c in tbl_lines[0].strip('|').split('|')]
            body = [[c.strip() for c in row.strip('|').split('|')] for row in tbl_lines[1:]]
            t = doc.add_table(rows=1 + len(body), cols=len(header)); t.style = 'Light Grid Accent 1'
            for c, txt in enumerate(header):
                r = t.rows[0].cells[c].paragraphs[0].add_run(txt); r.bold = True
            for r_idx, row in enumerate(body, start=1):
                for c, txt in enumerate(row):
                    if c < len(t.rows[r_idx].cells):
                        add_inline(t.rows[r_idx].cells[c].paragraphs[0], txt)
            doc.add_paragraph(); continue

        if line.strip() == '---':
            doc.add_paragraph().add_run('').add_break(); i += 1; continue
        if re.match(r'^[\-\*] ', line):
            add_inline(doc.add_paragraph(style='List Bullet'), line[2:].strip()); i += 1; continue
        if re.match(r'^\d+\.\s', line):
            add_inline(doc.add_paragraph(style='List Number'), re.sub(r'^\d+\.\s', '', line).strip()); i += 1; continue
        if line.startswith('> '):
            add_inline(doc.add_paragraph(style='Intense Quote'), line[2:].strip()); i += 1; continue
        if line.strip() == '':
            i += 1; continue

        para_text = line; i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(
            ('#', '|', '- ', '* ', '> ', '```', '![')
        ) and not re.match(r'^\d+\.\s', lines[i]) and not CAPTION_RE.match(lines[i].strip()):
            para_text += ' ' + lines[i].strip(); i += 1
        add_inline(doc.add_paragraph(), para_text)

    doc.save(OUT)
    print(f'wrote {OUT.stat().st_size/1024:.0f} KB to {OUT}')


if __name__ == '__main__':
    main()
