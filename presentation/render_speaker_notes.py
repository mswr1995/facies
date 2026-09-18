"""Render speaker-notes.md to speaker-notes.pdf.

Standalone on purpose: build_presentation.py still holds the older embedded
script and would overwrite the revised notes if rerun.
"""
import re
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
SUP = Path('/System/Library/Fonts/Supplemental')
pdfmetrics.registerFont(TTFont('Arial', SUP / 'Arial.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Bold', SUP / 'Arial Bold.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Italic', SUP / 'Arial Italic.ttf'))
pdfmetrics.registerFontFamily('Arial', normal='Arial', bold='Arial-Bold', italic='Arial-Italic')

NAVY, MUTED, GOLD = '#1b2a4a', '#5b6472', '#8a6a12'
S = getSampleStyleSheet()
S.add(ParagraphStyle('H1', fontName='Arial-Bold', fontSize=19, leading=24, textColor=NAVY, spaceAfter=10))
S.add(ParagraphStyle('H2', fontName='Arial-Bold', fontSize=14, leading=18, textColor=NAVY, spaceBefore=14, spaceAfter=6))
S.add(ParagraphStyle('Meta', fontName='Arial-Bold', fontSize=10, leading=14, textColor=MUTED, spaceAfter=6))
S.add(ParagraphStyle('Idea', fontName='Arial-Bold', fontSize=11, leading=16, textColor=GOLD, spaceAfter=8))
S.add(ParagraphStyle('Body', fontName='Arial', fontSize=11, leading=16, spaceAfter=8))
S.add(ParagraphStyle('Line', fontName='Arial', fontSize=12, leading=18, leftIndent=10, spaceAfter=3))
S.add(ParagraphStyle('Cue', fontName='Arial-Italic', fontSize=10, leading=14, textColor=MUTED, spaceBefore=6, spaceAfter=4))
S.add(ParagraphStyle('Cell', fontName='Arial', fontSize=10, leading=13))


def inline(text):
    text = escape(text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<i>\1</i>', text)
    return text


def render(md_path=HERE / 'speaker-notes.md', pdf_path=HERE / 'speaker-notes.pdf'):
    lines = md_path.read_text().split('\n')
    story, rows, mode = [], [], None
    i = 0
    while i < len(lines):
        raw = lines[i].rstrip()
        i += 1
        if raw.startswith('|'):
            cells = [c.strip() for c in raw.strip('|').split('|')]
            if set(''.join(cells)) <= set('-: '):
                continue
            rows.append([Paragraph(inline(c), S['Cell']) for c in cells])
            continue
        if rows:
            t = Table(rows, colWidths=[110, 379])
            t.setStyle(TableStyle([
                ('GRID', (0, 0), (-1, -1), 0.4, '#c8ccd4'),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('BACKGROUND', (0, 0), (-1, 0), '#eef1f6'),
                ('LEFTPADDING', (0, 0), (-1, -1), 6),
                ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
            story += [t, Spacer(1, 10)]
            rows = []
        if not raw or raw == '---':
            continue
        if raw.startswith('# '):
            story.append(Paragraph(inline(raw[2:]), S['H1']))
        elif raw.startswith('## '):
            if re.match(r'## \d\d\.', raw):
                story.append(PageBreak())
            story.append(Paragraph(inline(raw[3:]), S['H2']))
            mode = None
        elif raw.startswith('**Timing:'):
            story.append(Paragraph(inline(raw.strip('*').replace('Timing:', 'Timing:')), S['Meta']))
        elif raw.startswith('**THE ONE IDEA:**'):
            story.append(Paragraph(inline(raw), S['Idea']))
        elif raw.strip() == '**SAY**':
            mode = 'say'
            story.append(Paragraph('SAY', S['Meta']))
        elif raw.startswith('**CUE:**'):
            mode = None
            story.append(Paragraph(inline(raw), S['Cue']))
        elif raw.startswith('- '):
            story.append(Paragraph('•&nbsp;&nbsp;' + inline(raw[2:]), S['Body']))
        elif mode != 'say' and re.match(r'\d+\. ', raw):
            story.append(Paragraph(inline(raw), S['Body']))
        else:
            story.append(Paragraph(inline(raw), S['Line' if mode == 'say' else 'Body']))
    doc = SimpleDocTemplate(str(pdf_path), pagesize=(595, 842),
                            leftMargin=53, rightMargin=53, topMargin=48, bottomMargin=48,
                            title='UBMK 2026 speaker notes')
    doc.build(story)
    print(f'Wrote {pdf_path}')


if __name__ == '__main__':
    render()
