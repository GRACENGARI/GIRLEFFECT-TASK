"""
Convert corpus/srh_faq.txt to a polished PDF.
Run: python make_pdf.py
Output: corpus/srh_faq.pdf
"""

from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, HRFlowable, PageBreak
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = Path(__file__).parent
INPUT_PATH = BASE_DIR / "corpus" / "srh_faq.txt"
OUTPUT_PATH = BASE_DIR / "corpus" / "srh_faq.pdf"

# ---------------------------------------------------------------------------
# Colour palette (Girl Effect purple tones)
# ---------------------------------------------------------------------------
PURPLE_DARK   = colors.HexColor("#4A1A6E")
PURPLE_MID    = colors.HexColor("#7B2FA0")
PURPLE_LIGHT  = colors.HexColor("#D9B8F5")
GREY_TEXT     = colors.HexColor("#3A3A3A")
GREY_LIGHT    = colors.HexColor("#F5F0FA")

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "DocTitle",
    parent=styles["Normal"],
    fontName="Helvetica-Bold",
    fontSize=22,
    textColor=PURPLE_DARK,
    spaceAfter=6,
    alignment=TA_CENTER,
)

subtitle_style = ParagraphStyle(
    "DocSubtitle",
    parent=styles["Normal"],
    fontName="Helvetica",
    fontSize=12,
    textColor=PURPLE_MID,
    spaceAfter=4,
    alignment=TA_CENTER,
)

meta_style = ParagraphStyle(
    "DocMeta",
    parent=styles["Normal"],
    fontName="Helvetica-Oblique",
    fontSize=9,
    textColor=colors.grey,
    spaceAfter=2,
    alignment=TA_CENTER,
)

section_style = ParagraphStyle(
    "SectionHead",
    parent=styles["Normal"],
    fontName="Helvetica-Bold",
    fontSize=13,
    textColor=colors.white,
    backColor=PURPLE_MID,
    spaceBefore=14,
    spaceAfter=8,
    leftIndent=-12,
    rightIndent=-12,
    borderPad=6,
)

question_style = ParagraphStyle(
    "Question",
    parent=styles["Normal"],
    fontName="Helvetica-Bold",
    fontSize=10,
    textColor=PURPLE_DARK,
    spaceBefore=10,
    spaceAfter=3,
    leftIndent=0,
)

answer_style = ParagraphStyle(
    "Answer",
    parent=styles["Normal"],
    fontName="Helvetica",
    fontSize=10,
    textColor=GREY_TEXT,
    spaceBefore=0,
    spaceAfter=6,
    leftIndent=12,
    leading=15,
)

# ---------------------------------------------------------------------------
# Parse the .txt corpus into structured blocks
# ---------------------------------------------------------------------------
def parse_corpus(text: str):
    """
    Returns a list of dicts:
      {"type": "title",   "text": ...}
      {"type": "section", "text": ...}
      {"type": "q",       "text": ...}
      {"type": "a",       "text": ...}
    """
    blocks = []
    in_header = True

    for raw_line in text.splitlines():
        line = raw_line.strip()

        # Skip separator lines
        if set(line) <= {"=", "-", " "} and len(line) > 4:
            continue

        if not line:
            continue

        # Document title block (first non-separator lines)
        if in_header and line.startswith("SEXUAL AND REPRODUCTIVE"):
            blocks.append({"type": "title", "text": line})
            continue
        if in_header and line.startswith("For Young"):
            blocks.append({"type": "subtitle", "text": line})
            continue
        if in_header and line.startswith("Source:"):
            blocks.append({"type": "meta", "text": line})
            in_header = False
            continue

        # Section headings  e.g.  "SECTION 1: PUBERTY AND BODY CHANGES"
        if line.startswith("SECTION "):
            # strip the "SECTION N: " prefix for cleaner heading
            heading = line.split(":", 1)[-1].strip().title()
            blocks.append({"type": "section", "text": heading})
            continue

        # END marker
        if line.startswith("END OF DOCUMENT"):
            break

        # Q / A lines
        if line.startswith("Q:"):
            blocks.append({"type": "q", "text": line[2:].strip()})
            continue
        if line.startswith("A:"):
            blocks.append({"type": "a", "text": line[2:].strip()})
            continue

        # Continuation of previous answer (bullet lines, wrapped text)
        if blocks and blocks[-1]["type"] == "a":
            blocks[-1]["text"] += " " + line
        elif blocks and blocks[-1]["type"] == "q":
            blocks[-1]["text"] += " " + line

    return blocks


# ---------------------------------------------------------------------------
# Build PDF
# ---------------------------------------------------------------------------
def build_pdf():
    raw_text = INPUT_PATH.read_text(encoding="utf-8")
    blocks   = parse_corpus(raw_text)

    doc = SimpleDocTemplate(
        str(OUTPUT_PATH),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.2 * cm,
        bottomMargin=2.2 * cm,
        title="Sexual and Reproductive Health FAQ",
        author="Girl Effect Health Information Resource",
    )

    story = []

    # Cover / title block
    story.append(Spacer(1, 1.2 * cm))
    story.append(Paragraph("Sexual &amp; Reproductive Health FAQ", title_style))
    story.append(Paragraph("For Young Women and Girls (Ages 15–24)", subtitle_style))
    story.append(Paragraph("Girl Effect Health Information Resource", meta_style))
    story.append(Spacer(1, 0.3 * cm))
    story.append(HRFlowable(width="100%", thickness=2, color=PURPLE_LIGHT, spaceAfter=16))

    for block in blocks:
        btype = block["type"]
        text  = block["text"]

        if btype == "title":
            pass   # already handled above

        elif btype == "subtitle":
            pass   # already handled above

        elif btype == "meta":
            pass   # already handled above

        elif btype == "section":
            # Thin rule before each section
            story.append(Spacer(1, 0.2 * cm))
            story.append(HRFlowable(width="100%", thickness=1, color=PURPLE_LIGHT))
            story.append(Paragraph(f"&#160;&#160;{text}", section_style))

        elif btype == "q":
            story.append(Paragraph(f"Q: {text}", question_style))

        elif btype == "a":
            # Replace bullet dashes with real bullets for readability
            answer_text = text.replace("- ", "• ").replace("\n- ", "\n• ")
            # Escape ampersands for ReportLab
            answer_text = answer_text.replace("&", "&amp;")
            story.append(Paragraph(answer_text, answer_style))

    # Footer note
    story.append(Spacer(1, 0.6 * cm))
    story.append(HRFlowable(width="100%", thickness=1, color=PURPLE_LIGHT))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(
        "This document is intended for educational purposes. "
        "Always consult a qualified healthcare provider for personal medical advice.",
        meta_style,
    ))

    doc.build(story)
    print(f"PDF created: {OUTPUT_PATH}")
    print(f"Size: {OUTPUT_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    build_pdf()
