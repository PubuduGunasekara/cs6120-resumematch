"""The cover letter PDF: layout inputs, characters outside Latin-1, file names."""

import io

from pypdf import PdfReader

from resumematch.frontend.letter_pdf import (
    LetterHeader,
    file_name,
    header_blocks,
    latin1,
    letter_pdf,
)

HEADER = LetterHeader("Maria Delgado", "maria@example.com | 555-010-2000", "December 5, 2026",
                      "Southcoast Health", "RN ICU")


def _pages(pdf: bytes) -> list[str]:
    return [page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages]


def test_pdf_holds_the_header_and_every_paragraph():
    pdf = letter_pdf(HEADER, ["I am applying for the RN ICU role.", "I hold ACLS and BLS."])
    assert pdf.startswith(b"%PDF-")
    (text,) = _pages(pdf)
    for part in ("Maria Delgado", "December 5, 2026", "Southcoast Health", "Re: RN ICU", "I hold ACLS and BLS."):
        assert part in text


def test_header_blocks_leave_out_missing_fields():
    blocks = header_blocks(LetterHeader(None, None, "December 5, 2026", None, "Data Engineer"))
    assert blocks == [["December 5, 2026"], ["Re: Data Engineer"]]
    assert header_blocks(None) == []


def test_typographic_characters_become_plain_and_others_do_not_fail():
    assert latin1("\u201cKafka\u201d \u2013 \ufb01ve years\u2026") == '"Kafka" - five years...'
    assert latin1("Jos\u00e9 O\u2019Connell") == "Jos\u00e9 O'Connell"
    assert latin1("\u674e\u534e") == "??"
    letter_pdf(LetterHeader("\u674e\u534e", None, "December 5, 2026", None, "Engineer"), ["\u2022 Python"])


def test_file_name_uses_the_company():
    assert file_name(HEADER) == "cover-letter-southcoast-health.pdf"
    assert file_name(LetterHeader(None, None, "x", "AT&T  Inc.", "y")) == "cover-letter-at-t-inc.pdf"
    assert file_name(None) == "cover-letter.pdf"


def test_a_long_letter_flows_onto_a_second_page():
    pages = _pages(letter_pdf(HEADER, ["Plain sentence about the work. " * 60] * 4))
    assert len(pages) > 1 and "Maria Delgado" in pages[0] and "work." in pages[-1]
