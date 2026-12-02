"""Contact details are removed from text that goes into the shared sample."""

import pytest

from resumematch.preprocess.redact import has_contacts, redact_contacts


def test_emails_and_phones_are_removed():
    text = ("Send resumes to jane.doe+jobs@gmail.com or hr@dbhds.virginia.gov. "
            "Call (555) 010-0199, 555.010.0123 or +1 555-010-0100.")
    out = redact_contacts(text)
    assert "gmail" not in out and "virginia.gov" not in out and "555" not in out
    assert out.count("[email removed]") == 2 and out.count("[phone removed]") == 3


# Layouts seen in real posting text, where a number is glued to the text
# before it or follows another redacted number. Digits are 555 test numbers.
@pytest.mark.parametrize("text", [
    "1 E. County Line Rd. Littleton, CO 80122555-010-0101cvsg.com",
    "Cell: [phone removed](555) 010-0102Email: [email removed]",
    "Desk no. 555-010-0103Email: [email removed]",
    "Tel: +1- 555-010-0104Email: [email removed]",
    "(C): [phone removed] || F: 555 010 0105Email: [email removed]",
    "Direct Number: 555-010-0106https://www.example.com/in/someone",
    "Fax:555.010.0107",
    "Phone 555/010-0108 Fax: 555/010-0109Email: [email removed]",
    "or call the office at 800- 555-0110, or",
    "by fax to (555) 010‐0111. Call 1‐555‐010‐0112 (TTY).",
    "or reach me at (555)-010-0113.",
])
def test_glued_phone_numbers_are_removed(text):
    out = redact_contacts(text)
    assert not any(s in out for s in ("010-01", "010 01", "010.01", ") 010", "555-01", "010‐01"))
    assert not has_contacts(out)


def test_obfuscated_email_is_removed():
    out = redact_contacts("Reach Sam Recruiter at sam(at)example.com or SAM [at] example.co.uk")
    assert "example.com" not in out and "example.co.uk" not in out
    assert out.count("[email removed]") == 2


@pytest.mark.parametrize("text", [
    "Requires 3-5 years of experience, a $85,000-95,000 salary range, ISO 9001:2015, and 40 hours/week.",
    "Worked 2019-2023 on teams of 10-15; budget of 1,200,000; ZIP 80122.",
    "Salary: $120,000 - $150,000 per year, plus 401(k) and 15 days PTO.",
])
def test_requirements_and_numbers_are_kept(text):
    assert redact_contacts(text) == text
    assert not has_contacts(text)


def test_empty_values_pass_through():
    assert redact_contacts(None) is None and redact_contacts("") == ""
    assert not has_contacts(None) and not has_contacts("")
