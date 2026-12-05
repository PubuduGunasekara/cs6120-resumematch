"""Builds the gap-analysis prompt from the resume + retrieved job-posting
chunks, and turns the LLM's answer into a structured, citable result.

Direction: resume is the query, retrieved chunks are candidate job
postings. The model says which requirements in those postings the
resume evidences and which it doesn't, citing excerpts by number; every
citation is resolved in code against the actual retrieved record
(job_id / job_posting_url), never taken from the model's own text.

Two guarantees, and which layer provides each:
  - SHAPE (valid JSON, at most 8 items per list, excerpt numbers in
    range, required fields present) comes from constrained decoding:
    the JSON schema below is compiled by Ollama into a grammar, so the
    model cannot emit anything else. Prompt instructions alone did not
    work: both local models ignored length/format instructions and the
    hand-parsed text format failed in 3 of 5 baseline runs.
  - TRUTH of a match comes from code: each matched item quotes the
    resume, and evidence_in_resume checks the quote really occurs in it.
    Unverifiable claims go to `unverified`, never `matched`.
  - GROUNDING of every claim on both sides also comes from code
    (check_claims): a requirement must appear in the posting it cites; a
    matched quote must mention the requirement; a "missing" requirement
    must not be something the resume plainly contains. Measured before
    these checks (llama3.2:3b, 6 runs): 73% of "matched" requirements
    were not in the cited posting at all -- the model listed the
    candidate's own skills and attached an arbitrary citation -- and 52%
    of "missing" items were skills the resume has.
These are lexical checks on key terms, so they can be fooled by
synonyms ("test-driven development" vs "unit testing" fails the
relevance check) -- they err toward "unverified", never toward a false
match. The UI shows each rejected claim with its reason.
"""

import json
import re
from dataclasses import dataclass, field

from resumematch.generation.ollama_client import OllamaClient
from resumematch.preprocess.text_normalize import normalize_extracted_text

MAX_ITEMS = 8           # per list; enforced by the schema, not by asking
MAX_TEXT_CHARS = 150    # per requirement/quote; stops runaway strings


@dataclass
class CitedClaim:
    requirement: str
    job_id: str
    job_posting_url: str | None
    supporting_excerpt: str
    # Matched claims only: the phrase the model quoted from the resume.
    resume_evidence: str | None = None
    claimed_as: str = "matched"  # what the model said: "matched" or "missing"
    issue: str | None = None     # why a check rejected it (None = passed)
    recited: bool = False        # code moved the citation to the posting that mentions it


@dataclass
class GapAnalysisResult:
    matched: list[CitedClaim]      # passed every check in check_claims
    missing: list[CitedClaim]      # in the cited posting, and not plainly in the resume
    # No longer requested from the model (no interface showed it, and it
    # cost generation time); kept so callers and stored results still work.
    overall_summary: str
    raw_response: str  # keep raw output for debugging
    # Claims (matched OR missing) that failed a check, each with .issue --
    # shown separately, never silently dropped, never presented as fact.
    unverified: list[CitedClaim] = field(default_factory=list)
    attempts: int = 1  # model calls needed (2 = first answer was unusable)


PROMPT_TEMPLATE = """You are checking a candidate's resume against excerpts from job postings.

JOB POSTING EXCERPTS (numbered; these describe the JOBS, not the candidate):
{retrieved_chunks}

CANDIDATE RESUME (the only source of evidence about the candidate):
<<<RESUME
{resume_text}
RESUME>>>

Pick the most important requirements from the job posting excerpts and check each one against the CANDIDATE RESUME.
- matched: the resume clearly shows the requirement. resume_quote must be a short exact phrase
  (at most 6 words) copied from between <<<RESUME and RESUME>>> that proves it. Never quote a job posting excerpt.
- missing: an excerpt asks for the requirement and the resume does not show it.
If you cannot copy a phrase from the resume that proves a requirement, it belongs in missing, not matched.
Write each requirement using the excerpt's own words (e.g. "Kubernetes", "AWS Lambda"), never words from the resume.
Only list requirements that the cited excerpt actually mentions.
Do not list the same requirement twice. Keep each requirement under 8 words.
excerpt is the number of the job posting excerpt that asks for the requirement.

Respond with JSON only."""

FORMAT_REMINDER = """

Your previous answer could not be used ({problem}). Respond again with JSON only."""


def response_schema(num_excerpts: int, max_items: int = MAX_ITEMS) -> dict:
    """JSON Schema for the answer, used for constrained decoding. The
    excerpt range is built from the actual number of retrieved chunks,
    so an out-of-range citation is impossible to generate."""
    excerpt = {"type": "integer", "minimum": 1, "maximum": max(num_excerpts, 1)}
    text = {"type": "string", "maxLength": MAX_TEXT_CHARS}
    return {
        "type": "object",
        "properties": {
            "matched": {
                "type": "array",
                "maxItems": max_items,
                "items": {
                    "type": "object",
                    "properties": {"requirement": text, "resume_quote": text, "excerpt": excerpt},
                    "required": ["requirement", "resume_quote", "excerpt"],
                },
            },
            "missing": {
                "type": "array",
                "maxItems": max_items,
                "items": {
                    "type": "object",
                    "properties": {"requirement": text, "excerpt": excerpt},
                    "required": ["requirement", "excerpt"],
                },
            },
        },
        "required": ["matched", "missing"],
    }


# Optional, for the per-job report: with one call over 5 postings and
# no instruction, the model drew most items from 1-2 postings and left
# others with nothing to show.
COVER_EACH = "\nInclude requirements from every excerpt, about the same number from each.\n"


def build_prompt(resume_text: str, retrieved_chunks: list[dict], cover_each: bool = False) -> str:
    chunks_text = "\n\n".join(
        f"[{i+1}] ({c.get('title', '')} at {c.get('company_name') or 'unknown company'}, job_id={c['job_id']}) {c['text']}"
        for i, c in enumerate(retrieved_chunks)
    )
    prompt = PROMPT_TEMPLATE.format(resume_text=resume_text, retrieved_chunks=chunks_text)
    if cover_each:
        prompt = prompt.replace("\nRespond with JSON only.", COVER_EACH + "\nRespond with JSON only.")
    return prompt


def _normalize(text: str) -> str:
    """Lowercase, punctuation -> spaces, whitespace collapsed. Keeps + and #
    (C++, C#). PDF line wraps become single spaces, so a phrase that
    wraps across lines in the resume still matches.

    First the same cleanup the resume gets when it is parsed
    (normalize_extracted_text: NFKC for ligatures and full-width forms,
    invisible characters removed, line-break hyphens joined), so the
    posting text and the model's quotes are compared on the same terms
    as the resume. Without it a ligature ("e\\ufb03cient") or a soft
    hyphen ("Kuber\\u00adnetes") became a space here and split the word."""
    text = normalize_extracted_text(text)
    return " ".join(re.sub(r"[^a-z0-9+#]+", " ", text.lower()).split())


def _joined_run(needle: list[str], hay: list[str]) -> bool:
    """True if the needle's words, joined, equal a run of whole words in
    hay, joined. Word breaks inside the run may differ ("node js" and
    "nodejs", "fine tuning" and "finetuning"), but the run must start and
    end on a word break, so "java" never matches inside "javascript"."""
    target = "".join(needle)
    if not target:
        return False
    for i in range(len(hay)):
        joined = ""
        for word in hay[i:]:
            joined += word
            if joined == target:
                return True
            if not target.startswith(joined):
                break
    return False


def evidence_in_resume(evidence: str, resume_text: str) -> bool:
    """True if the quoted phrase occurs in the resume as whole words,
    allowing a word written joined on one side and split on the other
    (_joined_run). This proves the quote is REAL, not that it's relevant
    to the requirement -- the UI shows the quote so a reader can judge that."""
    needle = _normalize(evidence)
    if not needle:
        return False
    haystack = _normalize(resume_text)
    return f" {needle} " in f" {haystack} " or _joined_run(needle.split(), haystack.split())


# Words that say nothing about WHICH skill a requirement is about.
_FILLER = set("""
a an the and or of in on with for to as at by from using use including such etc plus
experience experienced knowledge skills skill strong solid proven track record background
expertise exposure familiarity familiar proficiency proficient understanding ability able
years year hands working work excellent good basic advanced deep demonstrated
preferred required requirement nice have must services service tools tool concepts
development developer programming language languages environment environments
current s microsoft minimum certification certifications certificate certified technologies
""".split())


# Written-out names -> the abbreviation, applied to BOTH the requirement
# and the text it's checked against, so either spelling matches either.
# Real false gaps without it: "Certification in advanced cardiac life
# support" for a resume listing ACLS; "1 year of critical care RN
# experience" for six years in "intensive care units". Longest first.
_SYNONYMS = [
    (r"advanced cardiac life support", "acls"), (r"basic life support", "bls"),
    (r"pediatric advanced life support", "pals"), (r"critical care registered nurses?", "ccrn"),
    (r"(medical |surgical |cardiac |pediatric )?intensive care( units?)?", "icu"), (r"critical care", "icu"),
    (r"emergency (department|room)s?", "ed"), (r"registered nurses?", "rn"),
    (r"bachelor of science in nursing", "bsn"), (r"master of science in nursing", "msn"),
    (r"bachelor s?( degree)? (in|of) nursing", "bsn"), (r"master s?( degree)? (in|of) nursing", "msn"),
    (r"nurse practitioners?", "np"), (r"electronic (health|medical) records?", "ehr"),
    (r"certified public accountants?", "cpa"), (r"generally accepted accounting principles", "gaap"),
    (r"enterprise resource planning", "erp"), (r"computer aided design", "cad"),
    (r"lean six sigma", "six sigma"), (r"machine learning", "ml"), (r"artificial intelligence", "ai"),
    (r"continuous integration", "ci"), (r"amazon web services", "aws"), (r"google cloud( platform)?", "gcp"),
    # Spacing variants from parsing and from how postings write names.
    # "NoSQL databases" is one skill: the phrase becomes one term, so the
    # category rule below can match it.
    (r"git hub", "github"), (r"no ?sql( databases?| data ?stores?| stores?)?", "nosql"),
]
_SYNONYM_RES = [(re.compile(rf"\b{pattern}\b"), abbr) for pattern, abbr in _SYNONYMS]


def _canonical(normalized: str) -> str:
    for pattern, abbr in _SYNONYM_RES:
        normalized = pattern.sub(abbr, normalized)
    return normalized


def key_terms(requirement: str) -> list[str]:
    """The words that identify a requirement: "Experience with AWS Lambda"
    -> ["aws", "lambda"]. Empty for pure filler ("Strong skills").
    Bare numbers ("1+ years") are dropped: the checks are about WHAT,
    not how long."""
    return [t for t in _canonical(_normalize(requirement)).split() if t not in _FILLER and not t.isdigit()]


def _stem(word: str) -> str:
    """Plural -> singular, crudely: "certifications" -> "certification".
    Applied to both sides, so a wrong stem ("aws" -> "aw") still matches
    itself. Without it "Current BLS certification" was a "gap" for a
    resume listing "LICENSES AND CERTIFICATIONS ... BLS"."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


# A category term is shown by any of its members, one way only: a resume
# listing MongoDB shows "NoSQL databases", but "NoSQL" doesn't show MongoDB.
# Real false gaps in the browser checklist: "NoSQL databases" for a resume
# listing Redis and MongoDB; "Cloud technologies" for one listing AWS.
# Kept to members that always belong to the category.
_CATEGORY_MEMBERS = {
    "nosql": ("mongodb", "redis", "cassandra", "dynamodb", "couchbase", "couchdb", "neo4j", "hbase"),
    "cloud": ("aws", "azure", "gcp"),
}


def _found(terms: list[str], text: str) -> list[str]:
    words = _canonical(_normalize(text)).split()
    # Every word, plus every pair of neighbours written as one word, so a
    # term written joined ("NodeJS" -> nodejs) is found in "Node.js" (node js).
    haystack = {_stem(w) for w in words} | {_stem(a + b) for a, b in zip(words, words[1:], strict=False)}
    # The other way round: a requirement split in two ("Node.js" -> node, js)
    # is found in a text that writes it as one word ("NodeJS").
    joined = {t for a, b in zip(terms, terms[1:], strict=False) if _stem(a + b) in haystack for t in (a, b)}
    return [t for t in terms if _stem(t) in haystack or t in joined
            or any(_stem(m) in haystack for m in _CATEGORY_MEMBERS.get(t, ()))]


def _mentions(terms: list[str], text: str) -> bool:
    """At least half of the key terms appear in text."""
    return len(_found(terms, text)) * 2 >= len(terms)


# What the employer offers, not what the candidate needs. Seen as "missing
# skills" on non-tech resumes (nurse: "403(b) Retirement Savings plan",
# "Pension", "Relocation assistance"; engineer: "Medical, Dental, Vision"):
# the posting really says it, so no grounding check can reject it.
# Done in code only: telling llama3.2:3b "never list benefits" in the
# prompt cut verified gaps 2.8 -> 0.2 per run (SWE resume) and 4.3 -> 2.0
# (accountant) without reducing benefit claims at all (6 vs 6 in 6 runs).
# Kept narrow: bare "medical", "remote" or "vision" would hit "Medical-surgical
# experience", "remote patient monitoring" or "computer vision".
_BENEFIT = re.compile(
    r"\b(401\s*\(?k\)?|403\s*\(?b\)?|retirement|pension|dental|vision (insurance|coverage|plan)s?|insurance|"
    r"pto|paid time off|vacation|holidays?|parental leave|relocation|tuition|reimbursement|"
    r"salary|compensation|bonus(es)?|benefits?|perks?|wellness|hybrid|remote work|work from home|"
    r"flexible (schedule|hours)s?|schedules?|work.life balance|"
    # Perks text seen once whole postings went to the model (nurse run):
    r"child ?care|student loans?|loan (forgiveness|repayment)|subsid(y|ies|ized)|time off|"
    r"staffing (plans?|ratios?)|work environment|career (growth|development|advancement)|"
    r"discounts?|employee assistance|sign.on|shift differentials?|commut\w*|parking)\b",
    re.IGNORECASE,
)


# Policy text that survives boilerplate removal in some postings.
_EMPLOYER_STATEMENT = re.compile(
    r"\b(equal (employment )?opportunity|eoe|affirmative action|drug.free|background check|e.verify)\b",
    re.IGNORECASE)

# A requirement cut off mid-phrase: "Utilization of", "Experience with".
_INCOMPLETE = re.compile(r"\b(of|with|in|for|to|and|or|the|a|an|on|at|by|including)\W*$", re.IGNORECASE)


def check_claims(claims: list[CitedClaim], resume_text: str, retrieved_chunks: list[dict] | None = None) -> None:
    """Sets .issue on every claim that fails a grounding check (in place).

    Both lists:  the requirement must be in the posting it cites -- at
                 least half its key terms appear in that excerpt. If it
                 isn't but another retrieved posting mentions it, the
                 citation is moved there (.recited) instead of rejecting:
                 the model often cites the wrong number for a real
                 requirement ("TypeScript" cited to [2], asked for by [5]).
    matched:     the quote must be in the resume AND mention the
                 requirement (share a key term with it).
    missing:     the resume must not contain ALL of the requirement's
                 key terms ("AWS" listed as missing when the resume
                 says AWS is a contradiction, not a gap).
    Also rejected: employer benefits listed as requirements (_BENEFIT).
    """
    for claim in claims:
        terms = key_terms(claim.requirement)
        if not terms:
            claim.issue = "too vague to check against the posting"
            continue
        if _INCOMPLETE.search(claim.requirement):
            claim.issue = "an incomplete phrase, not a requirement"
            continue
        if _EMPLOYER_STATEMENT.search(claim.requirement):
            claim.issue = "a statement about the employer, not a requirement"
            continue
        if _BENEFIT.search(claim.requirement):
            claim.issue = "an employer benefit, not a requirement"
            continue
        if not _mentions(terms, claim.supporting_excerpt):
            other = next((c for c in retrieved_chunks or [] if _mentions(terms, c["text"])), None)
            if other is None:
                claim.issue = "none of the retrieved postings mention this requirement"
                continue
            claim.job_id, claim.job_posting_url = other["job_id"], other.get("job_posting_url")
            claim.supporting_excerpt, claim.recited = other["text"], True
        if claim.claimed_as == "matched":
            if not claim.resume_evidence or not evidence_in_resume(claim.resume_evidence, resume_text):
                claim.issue = "the quoted resume text isn't in the resume"
            elif not _found(terms, claim.resume_evidence):
                claim.issue = "the quoted resume text doesn't mention this requirement"
        elif len(_found(terms, resume_text)) == len(terms):
            claim.issue = "listed as missing, but the resume mentions it"


def parse_response(raw_response: str, retrieved_chunks: list[dict], resume_text: str | None = None) -> GapAnalysisResult:
    """
    Parses the model's JSON answer, resolving each excerpt number back
    to retrieved_chunks[N-1] for the real job_id/job_posting_url/excerpt.

    Constrained decoding should make every check below redundant; they
    stay because a schema bug, an Ollama version without format support,
    or output cut off at max_tokens would otherwise fail silently.

    If resume_text is given, every claim goes through check_claims and
    failures move to `unverified` with a reason. (None skips the checks --
    tests of the citation logic only.) Exact-duplicate requirements are
    collapsed.

    Raises ValueError (raw response included) on invalid JSON, a missing
    field, or an out-of-range excerpt -- never returns an empty result
    that looks like "no gaps found".
    """
    try:
        data = json.loads(raw_response)
        matched_items, missing_items = data["matched"], data["missing"]
        summary = str(data.get("summary", "")).strip()
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"Model response is not the expected JSON ({error}):\n{raw_response}") from error

    def to_claims(items: list, with_quote: bool) -> list[CitedClaim]:
        claimed_as = "matched" if with_quote else "missing"
        claims, seen = [], set()
        for item in items:
            try:
                requirement = str(item["requirement"]).strip()
                n = int(item["excerpt"])
                quote = str(item["resume_quote"]).strip() if with_quote else None
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Malformed item {item!r} ({error}):\n{raw_response}") from error
            if not (1 <= n <= len(retrieved_chunks)):
                raise ValueError(
                    f"Citation [{n}] is out of range (only {len(retrieved_chunks)} "
                    f"chunks were retrieved): {item!r}"
                )
            if not requirement or requirement.lower() in seen:
                continue
            seen.add(requirement.lower())
            chunk = retrieved_chunks[n - 1]
            claims.append(CitedClaim(
                requirement=requirement,
                job_id=chunk["job_id"],
                job_posting_url=chunk.get("job_posting_url"),
                supporting_excerpt=chunk["text"],
                resume_evidence=quote or None,
                claimed_as=claimed_as,
            ))
        return claims

    claimed = to_claims(matched_items, with_quote=True)
    missing = to_claims(missing_items, with_quote=False)

    if resume_text is not None:
        check_claims(claimed + missing, resume_text, retrieved_chunks)
    matched = [c for c in claimed if c.issue is None]
    unverified = [c for c in claimed + missing if c.issue is not None]
    missing = [c for c in missing if c.issue is None]

    return GapAnalysisResult(
        matched=matched,
        missing=missing,
        overall_summary=summary,
        raw_response=raw_response,
        unverified=unverified,
    )


def run_gap_analysis(
    resume_text: str,
    retrieved_chunks: list[dict],
    client: OllamaClient,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    num_ctx: int = 8192,
    max_attempts: int = 2,
    max_items: int = MAX_ITEMS,
    cover_each: bool = False,
) -> GapAnalysisResult:
    """
    Generates (schema-constrained) and parses the gap analysis. With
    constrained decoding the shape is guaranteed; the one retry remains
    for the cases that can still produce unusable output (cut off at
    max_tokens -> incomplete JSON, or an Ollama without schema support).
    Raises the last ValueError if every attempt fails.
    """
    base_prompt = build_prompt(resume_text, retrieved_chunks, cover_each=cover_each)
    schema = response_schema(len(retrieved_chunks), max_items=max_items)
    prompt = base_prompt
    last_error: ValueError | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            raw = client.generate(
                prompt, temperature=temperature, max_tokens=max_tokens, num_ctx=num_ctx, schema=schema
            )
            result = parse_response(raw, retrieved_chunks, resume_text=resume_text)
            result.attempts = attempt
            return result
        except ValueError as error:  # includes GenerationTruncatedError
            last_error = error
            problem = str(error).splitlines()[0][:200]
            prompt = base_prompt + FORMAT_REMINDER.format(problem=problem)
    assert last_error is not None
    raise last_error
