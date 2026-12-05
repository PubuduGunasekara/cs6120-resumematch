"""Tests for the cover letter header (Phase 3): built from the resume and
the posting in code, never written by the model."""

from datetime import date
from pathlib import Path

import pytest

from resumematch.generation.tailor import LetterHeader, clean_role, draft_letter, letter_header
from resumematch.ingest.parse_resume import parse_resume


def test_header_comes_from_the_resume_and_the_posting():
    resume = parse_resume(Path("eval/resumes/08_cloud_solutions_architect_senior.pdf"))
    header = letter_header(resume, "AWS Cloud Architect (W2 Only)", "iPivot", today=date(2026, 12, 4))
    assert header == LetterHeader(
        name="Marcus Thompson",
        contact="Atlanta, GA | marcus.thompson@example.com | (555) 010-0148",
        date_text="December 4, 2026",
        company="iPivot",
        role="AWS Cloud Architect",
    )


@pytest.mark.parametrize("title, role", [
    # Titles from eval/labels/retrieval.csv.
    ("AWS Cloud Architect (W2 Only)", "AWS Cloud Architect"),
    ("System Administrator (Direct Hire, On-Site, W2 Only)", "System Administrator"),
    ("Sr. Solutions Architect III (5093)", "Sr. Solutions Architect III"),
    ("Threat Hunting Analyst /Information Technology Specialist 3 (Information Security), ref 5774M-10BR",
     "Threat Hunting Analyst /Information Technology Specialist 3 (Information Security)"),
    ("Senior Backend Engineer, Treat Team", "Senior Backend Engineer, Treat Team"),
])
def test_clean_role_drops_hiring_terms_only(title, role):
    assert clean_role(title) == role


def test_header_leaves_out_what_the_resume_does_not_show():
    header = letter_header("PROFESSIONAL SUMMARY\nBackend engineer with 5 years.", "Data Engineer", None,
                           today=date(2026, 1, 9))
    assert (header.name, header.contact, header.company, header.date_text) == (None, None, None, "January 9, 2026")


@pytest.mark.parametrize("name", ["Brian O'Connell", "Fatima Al-Sayed", "José García"])
def test_names_with_apostrophes_hyphens_and_accents_are_kept(name):
    assert letter_header(f"{name}\nAnalyst", "Analyst", "Acme", today=date(2026, 12, 4)).name == name


def test_draft_letter_returns_the_header_even_without_evidence():
    # No bullets and no evidence: the letter stops before calling the model.
    result = draft_letter("Jane Doe\njane@example.com", "Analyst (Remote)", "Acme", "SQL", [], client=None,
                          today=date(2026, 12, 4))
    assert result.header == LetterHeader("Jane Doe", "jane@example.com", "December 4, 2026", "Acme", "Analyst")
