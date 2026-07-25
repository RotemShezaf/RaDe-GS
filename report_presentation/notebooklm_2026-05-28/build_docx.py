#!/usr/bin/env python3
"""Convert fifth_version_report.md to a DOCX using python-docx (no pandoc).

Custom-rolled Markdown → DOCX: handles headings, bold/italic inline,
fenced code blocks, simple GFM tables, and bullet lists. Good enough for
this report's structure; not a general-purpose converter.
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE

BASE = Path('/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28')
MD = BASE / 'fifth_version_report.md'
OUT = BASE / 'fifth_version_report.docx'

# ---------------------------- inline parsing ---------------------------------

INLINE_RE = re.compile(
    r'(\*\*([^*\n]+)\*\*)'      # bold
    r'|(\*([^*\n]+)\*)'         # italic
    r'|(`([^`\n]+)`)'           # code
    r'|(\[([^\]]+)\]\(([^)]+)\))'  # link
)


def add_inline(p, text):
    """Add a string with **bold** / *italic* / `code` / [text](url) to a paragraph."""
    last = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > last:
            p.add_run(text[last:m.start()])
        if m.group(1):
            r = p.add_run(m.group(2)); r.bold = True
        elif m.group(3):
            r = p.add_run(m.group(4)); r.italic = True
        elif m.group(5):
            r = p.add_run(m.group(6))
            r.font.name = 'Consolas'; r.font.size = Pt(10)
        elif m.group(7):
            r = p.add_run(f'{m.group(8)} ({m.group(9)})')
            r.font.color.rgb = RGBColor(0x1A, 0x4D, 0x99)
            r.font.underline = True
        last = m.end()
    if last < len(text):
        p.add_run(text[last:])


# ---------------------------- main ------------------------------------------

def main():
    doc = Document()

    # Wide-ish margins
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(1.0)
        s.top_margin = s.bottom_margin = Inches(0.9)

    # Tweak normal style
    normal = doc.styles['Normal']
    normal.font.name = 'Calibri'
    normal.font.size = Pt(11)

    lines = MD.read_text().splitlines()
    i = 0
    in_code = False
    while i < len(lines):
        line = lines[i]

        # fenced code block
        if line.startswith('```'):
            in_code = not in_code
            i += 1
            continue
        if in_code:
            p = doc.add_paragraph()
            r = p.add_run(line)
            r.font.name = 'Consolas'; r.font.size = Pt(9)
            i += 1
            continue

        # Page break before each major H2 except the first
        if line.startswith('## ') and not line.startswith('## Abstract') and not line.startswith('## Table of Contents'):
            # nothing — just keep flow; don't force page breaks
            pass

        # Heading 1
        if line.startswith('# '):
            doc.add_heading(line[2:].strip(), level=0 if 'Fifth Version' not in line else 0)
            i += 1
            continue

        # Headings
        if line.startswith('## '):
            doc.add_heading(line[3:].strip(), level=1)
            i += 1
            continue
        if line.startswith('### '):
            doc.add_heading(line[4:].strip(), level=2)
            i += 1
            continue
        if line.startswith('#### '):
            doc.add_heading(line[5:].strip(), level=3)
            i += 1
            continue

        # Tables (GFM-style: header line, separator, rows)
        if line.startswith('| ') and i + 1 < len(lines) and re.match(r'^\|[-:\s|]+\|$', lines[i + 1]):
            tbl_lines = [line]
            i += 1  # skip header
            i += 1  # skip separator
            while i < len(lines) and lines[i].startswith('|'):
                tbl_lines.append(lines[i]); i += 1
            header = [c.strip() for c in tbl_lines[0].strip('|').split('|')]
            body = [[c.strip() for c in row.strip('|').split('|')] for row in tbl_lines[1:]]
            t = doc.add_table(rows=1 + len(body), cols=len(header))
            t.style = 'Light Grid Accent 1'
            for c, txt in enumerate(header):
                cell = t.rows[0].cells[c]
                p = cell.paragraphs[0]
                r = p.add_run(txt); r.bold = True
            for r_idx, row in enumerate(body, start=1):
                for c, txt in enumerate(row):
                    if c >= len(t.rows[r_idx].cells):
                        continue
                    cell = t.rows[r_idx].cells[c]
                    p = cell.paragraphs[0]
                    add_inline(p, txt)
            doc.add_paragraph()
            continue

        # Horizontal rule
        if line.strip() == '---':
            doc.add_paragraph().add_run('').add_break()
            i += 1
            continue

        # Bullet
        if re.match(r'^[\-\*] ', line):
            p = doc.add_paragraph(style='List Bullet')
            add_inline(p, line[2:].strip())
            i += 1
            continue

        # Numbered list
        if re.match(r'^\d+\.\s', line):
            p = doc.add_paragraph(style='List Number')
            add_inline(p, re.sub(r'^\d+\.\s', '', line).strip())
            i += 1
            continue

        # Blockquote
        if line.startswith('> '):
            p = doc.add_paragraph(style='Intense Quote')
            add_inline(p, line[2:].strip())
            i += 1
            continue

        # Plain text / paragraph
        if line.strip() == '':
            i += 1
            continue

        # accumulate consecutive text lines as one paragraph
        para_text = line
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(
            ('#', '|', '- ', '* ', '> ', '```')
        ) and not re.match(r'^\d+\.\s', lines[i]):
            para_text += ' ' + lines[i].strip()
            i += 1
        p = doc.add_paragraph()
        add_inline(p, para_text)

    doc.save(OUT)
    print(f'wrote {OUT.stat().st_size/1024:.0f} KB to {OUT}')


if __name__ == '__main__':
    main()
