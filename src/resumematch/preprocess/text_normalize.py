"""Cleans text extracted from PDF and Word resumes before anything matches against it.

pypdf and python-docx return the characters the file stores, which are
often not the characters a reader sees. A PDF built without a ToUnicode
map gives "efficient" with "ffi" as one ligature code point (U+FB03), a
word hyphenated at a line break comes out as "de-\\nvelopment", Word
writes curly quotes and en dashes, and bullets arrive glued to the text
(U+2022 then "Reduced"). Exact and fuzzy matching then miss requirements the resume
does show. tests/test_text_normalize.py has a PDF built to reproduce
these artifacts and checks each rule against what pypdf returns.

The rules only touch punctuation, whitespace and invisible characters.
Letters and digits are never changed, apart from what Unicode NFKC does
(ligatures and full-width forms become plain letters), and single line
breaks are kept because section splitting depends on them.
"""

import re
import unicodedata

# Removed outright: invisible in the document, but they split words for
# any matcher. Soft hyphen, zero-width space / non-joiner / joiner, word
# joiner, and the byte-order mark (also used as a zero-width no-break space).
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"))

# A soft hyphen marks where a word may break, so one directly before a line
# break means the word was split there: rejoin the two halves.
_SOFT_HYPHEN_BREAK = re.compile(r"\u00ad[ \t]*\n[ \t]*(?=\w)")

# Curly single and double quotes (including the low and reversed forms),
# Unicode dashes U+2010 to U+2015 and the minus sign U+2212, non-breaking
# spaces and tabs. NFKC already turns most non-breaking spaces into plain
# ones; they are listed so the rule doesn't depend on that.
_PUNCTUATION = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
    "\u2014": "-", "\u2015": "-", "\u2212": "-",
    "\u00a0": " ", "\u202f": " ", "\u2007": " ", "\t": " ",
})

# A bullet at the start of a line, with any spaces around it:
# U+2022, U+25CF, U+25AA (optionally followed by the emoji variation
# selector U+FE0F), U+25E6, U+2023, U+2219, U+00B7, and U+F0B7, the
# Symbol-font bullet that Word-made PDFs often carry.
_BULLET = re.compile(r"^ *(?:[\u2022\u25cf\u25aa\u25e6\u2023\u2219\u00b7\uf0b7]\ufe0f?)+ *", re.MULTILINE)

_SPACE_RUN = re.compile(r" {2,}")
_TRAILING_SPACE = re.compile(r" +$", re.MULTILINE)

# A hyphen ending a line, after a letter, with the next line starting with
# a letter. Joined only when that letter is lowercase (checked in
# _join_hyphen): "de-\nvelopment" is one word, "Spring-\nBoot" may not be.
_LINE_BREAK_HYPHEN = re.compile(r"(?<=[^\W\d_])-\n ?(?=[^\W\d_])")

# Three or more blank lines (four or more line breaks) become one blank line.
_BLANK_LINES = re.compile(r"\n{4,}")


def _join_hyphen(match: re.Match) -> str:
    return "" if match.string[match.end()].islower() else match.group()


def normalize_extracted_text(text: str) -> str:
    """
    Input:
        text: resume text as pypdf or python-docx returned it.
    Output:
        The same text with ligatures and full-width forms decomposed
        (NFKC), invisible characters removed, words hyphenated at a line
        break rejoined, curly quotes and Unicode dashes made ASCII, line-start
        bullets turned into "- ", and spaces and blank lines collapsed.
        Single line breaks are kept. Applying it twice gives the same result.
    """
    # Invisible characters go first: removing them after NFKC could leave a
    # base letter next to a combining mark that a second NFKC pass would merge.
    text = _SOFT_HYPHEN_BREAK.sub("", text)
    text = text.translate(_INVISIBLE)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_PUNCTUATION)
    text = _BULLET.sub("- ", text)
    text = _SPACE_RUN.sub(" ", text)
    text = _TRAILING_SPACE.sub("", text)
    text = _LINE_BREAK_HYPHEN.sub(_join_hyphen, text)
    return _BLANK_LINES.sub("\n\n", text)
