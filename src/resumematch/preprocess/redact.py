"""Removes contact details from posting text before it is shared.

Used when building the downloadable sample index. The postings are public
job ads, but some contain recruiters' personal emails and cell numbers,
and a bundle anyone can download should not republish them. The full
local index is built without redaction.

Posting text often has no space before a number ("CO 80122303-794-1188",
"Cell:(917) 283-6474"), so the phone pattern has no left word boundary.
It still needs separators between the digit groups, so requirement text
like "3-5 years" or "$85,000-95,000" is not touched. Over-redacting a job
code shaped like a phone number is harmless; missing a phone is not.
"""

import re

EMAIL = re.compile(
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}"          # name@example.com
    r"|[\w.+-]+\s?[(\[]at[)\]]\s?[\w-]+(?:\.[\w-]+)+",      # name(at)example.com
    re.IGNORECASE,
)
# Separators: space, dot, an ASCII or Unicode dash ("771‐3946"), or a
# slash after the area code ("386/329-0286"), with one optional extra
# space ("800- 552-5019").
_SEP = r"[\s.\-‐-―−]"
PHONE = re.compile(
    rf"(?:\+?1{_SEP}*)?(?:\(\d{{3}}\)\s?{_SEP}?\s?|\d{{3}}(?:{_SEP}|/)\s?)\d{{3}}{_SEP}\s?\d{{4}}(?!\d)"
)

EMAIL_MARK = "[email removed]"
PHONE_MARK = "[phone removed]"


def redact_contacts(text: str | None) -> str | None:
    if not text:
        return text
    return PHONE.sub(PHONE_MARK, EMAIL.sub(EMAIL_MARK, text))


def has_contacts(text: str | None) -> bool:
    """True if any email or phone pattern is left; used to check the sample before packing."""
    return bool(text) and bool(EMAIL.search(text) or PHONE.search(text))
