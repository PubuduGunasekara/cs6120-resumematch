"""The cover letter as a PDF file, for the download button.

The browser sends back the letter it shows: the header (built from the
resume and the posting by code) and the paragraphs that passed the checks.
Nothing is stored on the server and nothing is generated here, so the file
holds the same text the user saw on the page.
"""

import re
import unicodedata
from dataclasses import dataclass

from fpdf import FPDF

from resumematch.preprocess.text_normalize import normalize_extracted_text

PAGE_MARGIN_MM = 25.4       # one inch on US Letter
BODY_PT = 11
LINE_MM = 5.6               # about 1.45 times the body size
PARAGRAPH_GAP_MM = 3.5

# The PDF core fonts (Helvetica here) only cover Latin-1. Curly quotes,
# Unicode dashes and ligatures are made plain first; these few are not
# handled by that step. Anything still outside Latin-1 (a name in another
# script) becomes "?" so the download never fails.
_EXTRA = str.maketrans({"\u2022": "-", "\u2026": "...", "\u2122": "(TM)"})


@dataclass
class LetterHeader:
    name: str | None
    contact: str | None
    date_text: str
    company: str | None
    role: str


def latin1(text: str) -> str:
    """One line of text in characters Helvetica can show."""
    text = normalize_extracted_text(unicodedata.normalize("NFKC", text or "")).translate(_EXTRA)
    text = " ".join(text.split())
    return text.encode("latin-1", "replace").decode("latin-1")


def header_blocks(header: LetterHeader | None) -> list[list[str]]:
    """Sender, date, recipient: the same blocks the page shows, empty fields left out."""
    if header is None:
        return []
    blocks = [[header.name, header.contact], [header.date_text],
              [header.company, f"Re: {header.role}" if header.role else None]]
    return [[line for line in block if line] for block in blocks if any(block)]


def file_name(header: LetterHeader | None) -> str:
    """cover-letter-<company>.pdf, with the company in lowercase letters, digits and hyphens."""
    company = header.company if header else None
    slug = re.sub(r"[^a-z0-9]+", "-", latin1(company or "").lower()).strip("-")[:40].strip("-")
    return f"cover-letter-{slug}.pdf" if slug else "cover-letter.pdf"


def letter_pdf(header: LetterHeader | None, paragraphs: list[str]) -> bytes:
    """US Letter, one-inch margins, Helvetica 11 pt; the name in bold."""
    pdf = FPDF(format="letter", unit="mm")
    pdf.set_margins(PAGE_MARGIN_MM, PAGE_MARGIN_MM, PAGE_MARGIN_MM)
    pdf.set_auto_page_break(auto=True, margin=PAGE_MARGIN_MM)
    pdf.set_creator("ResumeMatch")
    pdf.set_title(latin1(f"Cover letter, {header.role}" if header and header.role else "Cover letter"))
    if header and header.name:
        pdf.set_author(latin1(header.name))
    pdf.add_page()

    for i, block in enumerate(header_blocks(header)):
        for j, line in enumerate(block):
            bold = i == 0 and j == 0 and header is not None and header.name == line
            pdf.set_font("Helvetica", "B" if bold else "", BODY_PT + 1 if bold else BODY_PT)
            pdf.multi_cell(0, LINE_MM, latin1(line), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(LINE_MM)

    pdf.set_font("Helvetica", "", BODY_PT)
    for text in paragraphs:
        text = latin1(text)
        if text:
            pdf.multi_cell(0, LINE_MM, text, align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(PARAGRAPH_GAP_MM)
    return bytes(pdf.output())
