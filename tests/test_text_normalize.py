"""Tests for normalize_extracted_text, one per rule, on real parsing output.

tests/fixtures/pdf_artifacts.pdf is built from pdf_artifacts.tex in the
same folder (no ToUnicode map, narrow column). PDF_RAW below is what
pypdf 5.1.0 returns for it; test_fixture_is_what_pypdf_returns checks
that still holds. Other raw strings are copied from parsing the synthetic
resumes in eval/resumes/, or come from a .docx built here with
python-docx, so the extraction path is the real one.
"""

import re
import unicodedata
from pathlib import Path

import pytest
from docx import Document
from docx.oxml import OxmlElement
from pypdf import PdfReader

from resumematch.frontend.render import highlight_spans
from resumematch.ingest.parse_resume import _parse_docx, _parse_pdf, parse_resume
from resumematch.preprocess.text_normalize import normalize_extracted_text as normalize

FIXTURE = Path(__file__).parent / "fixtures" / "pdf_artifacts.pdf"
RESUMES = Path("eval/resumes")
RESUME_FILES = sorted(p for p in RESUMES.glob("*.*") if p.suffix in (".pdf", ".docx"))


def raw_text(path: Path) -> str:
    """What pypdf or python-docx returns, before normalization."""
    return _parse_pdf(path) if path.suffix == ".pdf" else _parse_docx(path)


PDF_RAW = (
    "EXPERIENCE\nLed an e\ufb03cient work\ufb02ow\nwith \ufb02uent o\ufb04ine report-\n"
    "ing and con\ufb01gured the de-\nvelopment environment.\n"
    "\u2022Reduced \u201ccold start\u201d latency by 40%, 2019\u20132021 \u2014 end-to-end.\n"
    "\u2022Wrote Jenkins pipelines for the team\u2019s CI/CD."
)

PDF_NORMALIZED = (
    "EXPERIENCE\nLed an efficient workflow\nwith fluent offline reporting and configured the "
    "development environment.\n"
    '- Reduced "cold start" latency by 40%, 2019-2021 - end-to-end.\n'
    "- Wrote Jenkins pipelines for the team's CI/CD."
)


def test_fixture_is_what_pypdf_returns():
    assert PdfReader(str(FIXTURE)).pages[0].extract_text() == PDF_RAW


def test_parse_resume_normalizes_pdf():
    assert parse_resume(FIXTURE) == PDF_NORMALIZED


def test_parse_resume_normalizes_docx(tmp_path):
    # python-docx returns <w:tab/> as "\t"; NBSP, curly quotes, zero-width
    # and soft hyphens typed into Word come through unchanged.
    doc = Document()
    para = doc.add_paragraph("Skills:")
    para.add_run()._r.append(OxmlElement("w:tab"))
    para.add_run("Python,\u00a0SQL")
    doc.add_paragraph("\u2022\tLed the \u201cPayments\u201d team\u2019s devel\u00adop\u200bment")
    path = tmp_path / "artifacts.docx"
    doc.save(path)
    assert _parse_docx(path) == (
        "Skills:\tPython,\u00a0SQL\n"
        "\u2022\tLed the \u201cPayments\u201d team\u2019s devel\u00adop\u200bment"
    )
    assert parse_resume(path) == "Skills: Python, SQL\n- Led the \"Payments\" team's development"


# --- One test per rule ---------------------------------------------------------------------------

def test_nfkc_turns_ligatures_into_letters():
    # U+FB01 fi, U+FB02 fl, U+FB03 ffi, U+FB04 ffl, as pypdf returned them from the fixture.
    assert normalize("e\ufb03cient work\ufb02ow, o\ufb04ine, con\ufb01gured") == (
        "efficient workflow, offline, configured"
    )


def test_nfkc_turns_full_width_characters_into_ascii():
    assert normalize("\uff30\uff59\uff54\uff48\uff4f\uff4e \uff13\uff0e\uff11\uff11") == "Python 3.11"


def test_soft_hyphens_and_zero_width_characters_are_removed():
    assert normalize("Kuber\u00adnetes and Type\u200bScript\u200c, \u200dReact\u2060, \ufeffGo") == (
        "Kubernetes and TypeScript, React, Go"
    )


def test_soft_hyphen_at_a_line_break_joins_the_word():
    assert normalize("devel\u00ad\nopment") == "development"


def test_line_break_hyphen_is_joined_when_next_line_is_lowercase():
    # From the fixture: TeX hyphenated "reporting" and "development" at line breaks.
    assert normalize("offline report-\ning and the de-\nvelopment environment") == (
        "offline reporting and the development environment"
    )


def test_line_break_hyphen_in_a_compound_is_joined_too():
    # Known cost of the rule, from 04_ml_engineer_llm.pdf: "fine-tuning"
    # wrapped at its own hyphen, and the rule cannot tell that apart from
    # "de-\nvelopment", so it becomes "finetuning".
    raw = _parse_pdf(RESUMES / "04_ml_engineer_llm.pdf")
    assert "LoRA fine-\ntuning, prompt evaluation" in raw
    assert "LoRA finetuning, prompt evaluation" in normalize(raw)


@pytest.mark.parametrize("text", [
    "end-to-end",                     # in-line hyphens
    "CI/CD and Spring-\nBoot",        # next line starts with a capital
    "2019-\n2021",                    # digits, not letters
    "Skills -\nmore",                 # hyphen not attached to a word
    "Python-\n\nnext section",        # blank line between: not a wrapped word
])
def test_other_hyphens_are_left_alone(text):
    assert normalize(text) == text


def test_curly_quotes_become_straight():
    # From the fixture and accountant.docx style text.
    assert normalize("Reduced \u201ccold start\u201d latency for the team\u2019s \u2018core\u2019 API") == (
        "Reduced \"cold start\" latency for the team's 'core' API"
    )


@pytest.mark.parametrize("dash", ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212"])
def test_unicode_dashes_become_hyphen(dash):
    assert normalize(f"2019{dash}2021") == "2019-2021"


@pytest.mark.parametrize("bullet", ["\u2022", "\u25cf", "\u25aa\ufe0f", "\u25aa", "\u25e6", "\u2023",
                                    "\u2219", "\u00b7", "\uf0b7"])
def test_bullets_at_line_start_become_dash(bullet):
    assert normalize(f"EXPERIENCE\n{bullet} Built APIs\n{bullet}Shipped") == (
        "EXPERIENCE\n- Built APIs\n- Shipped"
    )


def test_bullets_from_real_parsing():
    # pypdf glues the bullet to the text (see PDF_RAW); python-docx gives
    # "\u2022 " plus the text for the bullets typed into accountant.docx.
    assert normalize("\u2022Reduced latency") == "- Reduced latency"
    docx = _parse_docx(RESUMES / "accountant.docx")
    assert "\n\u2022 Own the month-end close for two business units" in docx
    assert "\n- Own the month-end close for two business units" in normalize(docx)
    assert "\u2022" not in normalize(docx)


def test_bullet_inside_a_line_is_left_alone():
    assert normalize("Python \u00b7 SQL \u2022 Go") == "Python \u00b7 SQL \u2022 Go"


def test_non_breaking_spaces_and_tabs_become_spaces():
    assert normalize("Python,\u00a0SQL\tGo\u202fRust") == "Python, SQL Go Rust"


def test_runs_of_spaces_collapse():
    assert normalize("Java    Spring  Boot") == "Java Spring Boot"


def test_trailing_spaces_are_stripped_on_each_line():
    assert normalize("SKILLS   \nPython \t\nSQL\u00a0") == "SKILLS\nPython\nSQL"


def test_three_or_more_blank_lines_collapse_to_one():
    assert normalize("SUMMARY\n\n\n\nEXPERIENCE") == "SUMMARY\n\nEXPERIENCE"
    assert normalize("SUMMARY\n  \n\t\n \u00a0\n\nEXPERIENCE") == "SUMMARY\n\nEXPERIENCE"


def test_single_line_breaks_are_kept():
    text = "Jane Doe\nSUMMARY\nBackend engineer.\nEXPERIENCE\nBuilt APIs."
    assert normalize(text) == text


# --- Idempotence and safety -----------------------------------------------------------------------

def _raw_resumes():
    for path in RESUME_FILES:
        yield pytest.param(raw_text(path), id=path.name)
    yield pytest.param(PDF_RAW, id="pdf_artifacts")
    yield pytest.param(
        " \u2022\u2022 \ufb01x\u00ad\n\u00ad\u200b \u2014\u2013\n\n\n\n\n\u25aa\ufe0f  a-\n b\t\u201c\u2019 \n", id="mixed")


@pytest.mark.parametrize("raw", _raw_resumes())
def test_idempotent(raw):
    once = normalize(raw)
    assert normalize(once) == once


@pytest.mark.parametrize("raw", _raw_resumes())
def test_letters_and_digits_are_unchanged_apart_from_nfkc(raw):
    def alnum(text):
        return [c for c in text if c.isalnum()]
    assert alnum(normalize(raw)) == alnum(unicodedata.normalize("NFKC", raw))


@pytest.mark.parametrize("path", RESUME_FILES, ids=lambda p: p.name)
def test_eval_resumes_keep_their_line_breaks(path):
    # Section splitting depends on line breaks. The only lines an eval
    # resume may lose are those ending in a hyphen that gets joined.
    raw = raw_text(path)
    joins = len(re.findall(r"[A-Za-z]-\n[a-z]", raw))
    assert len(normalize(raw).splitlines()) == len(raw.splitlines()) - joins


# --- Highlighting -------------------------------------------------------------------------------

def test_highlight_finds_quotes_in_normalized_text_that_raw_text_hid():
    # The ligature and the line-break hyphen stop these quotes being found in pypdf's raw output.
    quotes = ["efficient workflow", "development environment"]
    assert highlight_spans(PDF_RAW, quotes) == []
    text = normalize(PDF_RAW)
    spans = highlight_spans(text, quotes)
    assert [text[s:e] for s, e in spans] == ["efficient workflow", "development environment"]


def test_highlight_finds_quotes_with_quotes_and_dashes():
    text = normalize(PDF_RAW)
    spans = highlight_spans(text, ['Reduced "cold start" latency by 40%, 2019-2021',
                                   "the team's CI/CD"])
    assert [text[s:e] for s, e in spans] == ['Reduced "cold start" latency by 40%, 2019-2021',
                                             "the team's CI/CD"]
