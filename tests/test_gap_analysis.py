"""Tests for gap_analysis: the JSON parser, resume-evidence verification,
the response schema, and the retry. Written against hand-constructed
model responses so they don't need Ollama running.
"""

import json
from pathlib import Path

import pytest

from resumematch.generation.gap_analysis import (
    MAX_ITEMS,
    CitedClaim,
    _found,
    check_claims,
    evidence_in_resume,
    key_terms,
    parse_response,
    response_schema,
    run_gap_analysis,
)
from resumematch.generation.ollama_client import GenerationTruncatedError
from resumematch.ingest.parse_resume import parse_resume


def make_chunks():
    return [
        {"job_id": "1", "section": "description", "job_posting_url": "https://x/1", "text": "Requires 3+ years Python."},
        {"job_id": "2", "section": "skills_desc", "job_posting_url": "https://x/2", "text": "Must know Kubernetes."},
    ]


RESUME = """TECHNICAL SKILLS
Languages: Java, Python, SQL
Backend: Spring Boot,
Node.js"""


def answer(matched=(), missing=(), summary="ok") -> str:
    return json.dumps({
        "matched": [{"requirement": r, "resume_quote": q, "excerpt": n} for r, q, n in matched],
        "missing": [{"requirement": r, "excerpt": n} for r, n in missing],
        "summary": summary,
    })


GOOD = answer(
    matched=[("Python programming", "Languages: Java, Python", 1),
             ("Kubernetes", "Deployed services on Kubernetes", 2)],  # quote not in RESUME
    missing=[("Kubernetes", 2)],
    summary="Good Python fit, no Kubernetes.",
)


# --- Citations resolve to the real retrieved record ---

def test_excerpt_numbers_resolve_to_retrieved_postings():
    result = parse_response(GOOD, make_chunks())
    assert result.matched[0].job_id == "1"
    assert result.matched[0].job_posting_url == "https://x/1"
    assert result.matched[0].supporting_excerpt == "Requires 3+ years Python."
    assert result.missing[0].job_id == "2"
    assert "Kubernetes" in result.overall_summary


def test_out_of_range_excerpt_raises():
    with pytest.raises(ValueError, match="out of range"):
        parse_response(answer(missing=[("Go", 99)]), make_chunks())


def test_invalid_json_raises_with_raw_response_included():
    with pytest.raises(ValueError) as exc_info:
        parse_response("not json at all", make_chunks())
    assert "not json at all" in str(exc_info.value)


def test_missing_field_raises():
    with pytest.raises(ValueError):
        parse_response(json.dumps({"matched": [], "summary": "x"}), make_chunks())  # no "missing"
    with pytest.raises(ValueError, match="Malformed item"):
        parse_response(json.dumps({"matched": [{"requirement": "x"}], "missing": []}), make_chunks())


def test_empty_lists_are_valid():
    result = parse_response(answer(summary="No overlap."), make_chunks(), resume_text=RESUME)
    assert result.matched == [] and result.missing == [] and result.unverified == []


def test_duplicate_requirements_are_collapsed():
    raw = answer(missing=[("Kubernetes", 2), ("kubernetes", 2), ("Go", 1)])
    assert [c.requirement for c in parse_response(raw, make_chunks()).missing] == ["Kubernetes", "Go"]


# --- Matches must quote the resume, verified in code ---

def test_quote_found_in_resume_is_a_verified_match():
    result = parse_response(GOOD, make_chunks(), resume_text=RESUME)
    assert [c.requirement for c in result.matched] == ["Python programming"]
    assert result.matched[0].resume_evidence == "Languages: Java, Python"


def test_quote_not_in_resume_goes_to_unverified_not_matched():
    # The real failure: a 3B model "quoted" job-posting text as resume evidence.
    result = parse_response(GOOD, make_chunks(), resume_text=RESUME)
    assert [c.requirement for c in result.unverified] == ["Kubernetes"]


def test_empty_quote_is_unverified():
    raw = answer(matched=[("Python", "  ", 1)])
    result = parse_response(raw, make_chunks(), resume_text=RESUME)
    assert result.matched == [] and len(result.unverified) == 1


def test_evidence_matching_ignores_case_punctuation_and_line_wraps():
    assert evidence_in_resume("backend: spring boot, node.js", RESUME)  # wraps across a line in RESUME
    assert not evidence_in_resume("Pyth", RESUME)  # whole words only
    assert not evidence_in_resume("   ", RESUME)


# --- The schema used for constrained decoding ---

def test_schema_caps_lists_and_bounds_excerpts_to_what_was_retrieved():
    schema = response_schema(num_excerpts=5)
    matched = schema["properties"]["matched"]
    assert matched["maxItems"] == MAX_ITEMS
    assert matched["items"]["properties"]["excerpt"] == {"type": "integer", "minimum": 1, "maximum": 5}
    assert set(matched["items"]["required"]) == {"requirement", "resume_quote", "excerpt"}
    assert schema["properties"]["missing"]["items"]["properties"]["excerpt"]["maximum"] == 5


# --- Retry ---

class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_schema_is_sent_to_the_model():
    client = FakeClient([GOOD])
    run_gap_analysis(RESUME, make_chunks(), client)
    sent = client.calls[0][1]["schema"]
    assert sent["properties"]["matched"]["items"]["properties"]["excerpt"]["maximum"] == 2


def test_unusable_answer_is_retried_with_a_reminder():
    client = FakeClient(["{not json", GOOD])
    result = run_gap_analysis(RESUME, make_chunks(), client)
    assert result.attempts == 2
    assert "could not be used" in client.calls[1][0]


def test_truncated_output_is_retried():
    client = FakeClient([GenerationTruncatedError('{"matched": [{"requ', 1024), GOOD])
    assert run_gap_analysis(RESUME, make_chunks(), client).attempts == 2


def test_gives_up_after_max_attempts_with_the_last_error():
    client = FakeClient(["garbage", "still garbage"])
    with pytest.raises(ValueError, match="still garbage"):
        run_gap_analysis(RESUME, make_chunks(), client, max_attempts=2)


# --- Two-sided grounding checks. Each case is a failure seen in real runs. ---

POSTING = "Expertise in React Native for iOS and Android. Experience with Node.js, TypeScript, AWS Lambda."
FULL_RESUME = "Mobile: React Native (Expo), Redux\nLanguages: Java, Python, JavaScript\nInfra: Docker, AWS"


def claim(req, kind="matched", quote=None, excerpt=POSTING):
    return CitedClaim(req, "1", None, excerpt, quote, claimed_as=kind)


def test_key_terms_drop_filler():
    assert key_terms("Strong experience with AWS Lambda") == ["aws", "lambda"]
    assert key_terms("Excellent skills") == []


def test_matched_requirement_must_be_in_the_cited_posting():
    # Real: "Java" matched and cited to a React Native posting that never mentions Java.
    c = claim("Java", quote="Languages: Java, Python")
    check_claims([c], FULL_RESUME, [{"job_id": "1", "text": POSTING}])
    assert c.issue == "none of the retrieved postings mention this requirement"


def test_matched_quote_must_mention_the_requirement():
    # Real: "Backend" <- "Node.js, Express, Kafka" (real quote, unrelated wording).
    c = claim("React Native", quote="Languages: Java, Python")
    check_claims([c], FULL_RESUME)
    assert c.issue == "the quoted resume text doesn't mention this requirement"


def test_fully_grounded_match_passes():
    c = claim("React Native", quote="React Native (Expo)")
    check_claims([c], FULL_RESUME)
    assert c.issue is None


def test_missing_item_the_resume_has_is_a_contradiction():
    # Real: "AWS", "Docker", "Python" listed as missing for a resume listing all three.
    c = claim("AWS", kind="missing")
    check_claims([c], FULL_RESUME)
    assert c.issue == "listed as missing, but the resume mentions it"


def test_partly_covered_missing_item_stays_missing():
    c = claim("AWS Lambda", kind="missing")  # resume has AWS, not Lambda
    check_claims([c], FULL_RESUME)
    assert c.issue is None


def test_missing_item_must_be_in_the_cited_posting():
    c = claim("Kubernetes", kind="missing")
    check_claims([c], FULL_RESUME)
    assert c.issue == "none of the retrieved postings mention this requirement"


def test_vague_requirement_is_rejected():
    c = claim("Strong skills", kind="missing")
    check_claims([c], FULL_RESUME)
    assert c.issue == "too vague to check against the posting"


def test_parse_response_routes_failed_missing_items_to_unverified():
    chunks = [{"job_id": "1", "job_posting_url": None, "text": POSTING}]
    raw = answer(missing=[("AWS", 1), ("TypeScript", 1)])
    result = parse_response(raw, chunks, resume_text=FULL_RESUME)
    assert [c.requirement for c in result.missing] == ["TypeScript"]
    assert [(c.requirement, c.claimed_as) for c in result.unverified] == [("AWS", "missing")]


def test_wrong_citation_is_repaired_to_the_posting_that_mentions_it():
    # Real: "TypeScript" matched and cited to [2]; posting [5] is the one asking for it.
    other = {"job_id": "5", "job_posting_url": "https://x/5", "text": "Experience with Node.js and TypeScript."}
    c = claim("TypeScript", quote="AWS, TypeScript", excerpt="A React Native role.")
    check_claims([c], FULL_RESUME + ", TypeScript", [{"job_id": "1", "text": "A React Native role."}, other])
    assert c.issue is None and c.recited
    assert c.job_id == "5" and c.job_posting_url == "https://x/5"


@pytest.mark.parametrize("benefit", [
    "403(b) Retirement Savings plan", "Pension", "Relocation assistance",
    "Medical, Dental, Vision", "Hybrid work arrangement", "Flexible schedules",
    "Tuition and certain License and Certification Reimbursement",
])
def test_employer_benefits_are_not_requirements(benefit):
    # Real: all of these came back as "missing" on nurse/engineer resumes.
    c = claim(benefit, kind="missing", excerpt=f"We offer {benefit}.")
    check_claims([c], FULL_RESUME)
    assert c.issue == "an employer benefit, not a requirement"


@pytest.mark.parametrize("requirement", [
    "Medical-surgical experience", "Remote patient monitoring", "Computer vision",
])
def test_benefit_check_does_not_catch_real_requirements(requirement):
    c = claim(requirement, kind="missing", excerpt=f"Requires {requirement}.")
    check_claims([c], FULL_RESUME)
    assert c.issue != "an employer benefit, not a requirement"


def test_plural_and_filler_differences_are_not_gaps():
    # Real false gaps: "Current BLS certification" vs "CERTIFICATIONS ... BLS";
    # "Microsoft Excel" vs "Excel (VLOOKUP, ...)".
    resume = "LICENSES AND CERTIFICATIONS\nACLS, BLS, PALS\nTools: Excel (VLOOKUP, pivot tables)"
    for req in ("Current BLS certification", "Microsoft Excel"):
        c = claim(req, kind="missing", excerpt=f"Requires {req}.")
        check_claims([c], resume)
        assert c.issue == "listed as missing, but the resume mentions it", req


def test_possessive_s_is_not_a_key_term():
    assert key_terms("Bachelor's degree") == ["bachelor", "degree"]


def test_spelled_out_names_match_abbreviations():
    # Real false gaps on the nurse resume.
    resume = "Staff Nurse, Medical Intensive Care Unit\nACLS, BLS, PALS\nMaria Delgado, RN"
    for req in ("Certification in advanced cardiac life support", "Minimum of 1 year of critical care RN experience"):
        c = claim(req, kind="missing", excerpt=f"Requires {req}.")
        check_claims([c], resume)
        assert c.issue == "listed as missing, but the resume mentions it", req


def test_incomplete_phrase_is_rejected():
    c = claim("Utilization of", kind="missing", excerpt="Utilization of invasive equipment.")
    check_claims([c], FULL_RESUME)
    assert c.issue == "an incomplete phrase, not a requirement"


@pytest.mark.parametrize("perk", ["Child care", "Student loan subsidies", "Generous levels of time off",
                                  "Supportive work environment with a focus on training"])
def test_perks_from_whole_postings_are_benefits(perk):
    c = claim(perk, kind="missing", excerpt=f"We offer {perk}.")
    check_claims([c], FULL_RESUME)
    assert c.issue == "an employer benefit, not a requirement"


def test_model_is_not_asked_for_an_unused_summary():
    # The free-text summary was generated on every call and shown nowhere.
    from resumematch.generation.gap_analysis import build_prompt
    schema = response_schema(num_excerpts=5)
    assert "summary" not in schema["properties"] and schema["required"] == ["matched", "missing"]
    assert "summary" not in build_prompt("resume", make_chunks()).lower().split("respond with json")[0].split("pick the most")[1]


# False gaps from the browser checklist (backend resume 01).
BACKEND_RESUME = ("Messaging and data: Apache Kafka, RabbitMQ, PostgreSQL, Redis, MongoDB\n"
                  "Cloud and tools: AWS (EC2, S3, SQS, RDS), Docker, Kubernetes, Jenkins, Gradle, Grafana, Git")


@pytest.mark.parametrize("req", ["NoSQL databases", "Experience with No-SQL stores", "Cloud technologies"])
def test_category_terms_are_shown_by_their_members(req):
    c = claim(req, kind="missing", excerpt=f"Requires {req}.")
    check_claims([c], BACKEND_RESUME)
    assert c.issue == "listed as missing, but the resume mentions it"


def test_a_member_quote_proves_a_category_requirement():
    c = claim("NoSQL databases", quote="PostgreSQL, Redis, MongoDB", excerpt="Experience with NoSQL databases.")
    check_claims([c], BACKEND_RESUME)
    assert c.issue is None


@pytest.mark.parametrize("req, resume", [
    ("NoSQL databases", "Databases: PostgreSQL, MySQL"),       # relational only
    ("Cloud technologies", "Docker, Kubernetes on premises"),  # no cloud provider
    ("MongoDB", "Experience with NoSQL databases"),            # categories never prove a member
])
def test_categories_do_not_create_matches(req, resume):
    assert key_terms(req) and not _found(key_terms(req), resume)


def test_spacing_variants_become_one_term():
    assert key_terms("GIT HUB") == key_terms("GitHub") == ["github"]
    assert key_terms("No-SQL") == key_terms("NoSQL") == ["nosql"]
    assert key_terms("Information Technology degree") == ["information", "technology", "degree"]

# Normalized text in the claim checks (Phase 1). Each case was a dropped
# match before: the old checks split the word or compared different spellings.


def test_ligatures_and_invisible_characters_in_a_posting_do_not_split_words():
    # The ligatures pypdf returns for tests/fixtures/pdf_artifacts.pdf, and a
    # soft hyphen and zero-width space as they come through from Word.
    assert _found(["efficient", "workflow"], "Led an e\ufb03cient work\ufb02ow") == ["efficient", "workflow"]
    assert _found(["kubernetes", "typescript"], "Kuber\u00adnetes and Type\u200bScript") == [
        "kubernetes", "typescript"]


def test_a_quote_with_a_ligature_is_found_in_the_resume():
    assert evidence_in_resume("e\ufb03cient work\ufb02ow", "Led an efficient workflow for the team")


@pytest.mark.parametrize("requirement, text", [
    ("Node.js", "Backend: NodeJS, Express"),
    ("NodeJS", "Backend: Node.js, Express"),
    ("TypeScript", "Frontend: Type Script, React"),
    ("LoRA fine-tuning", "LoRA finetuning, prompt evaluation"),
])
def test_joined_and_split_spellings_match(requirement, text):
    terms = key_terms(requirement)
    assert _found(terms, text) == terms


def test_a_missing_claim_for_a_skill_spelled_differently_is_rejected():
    c = claim("Node.js", kind="missing", excerpt="Experience with Node.js required.")
    check_claims([c], "Skills: NodeJS, Express, PostgreSQL")
    assert c.issue == "listed as missing, but the resume mentions it"


def test_a_hyphenated_quote_matches_the_parsed_resume():
    # 04_ml_engineer_llm.pdf wraps "fine-tuning" at its own hyphen, and
    # parse_resume joins it to "finetuning" (see tests/test_text_normalize.py).
    # The model quotes it the way the posting spells it.
    resume = parse_resume(Path("eval/resumes/04_ml_engineer_llm.pdf"))
    assert "LoRA finetuning" in resume
    c = claim("LoRA fine-tuning", quote="LoRA fine-tuning", excerpt="Hands-on LoRA fine-tuning of LLMs.")
    check_claims([c], resume)
    assert c.issue is None


@pytest.mark.parametrize("requirement, text", [
    ("Java", "JavaScript, TypeScript"),
    ("Script", "TypeScript"),
    ("Go", "Google Cloud"),
])
def test_joining_never_matches_inside_a_word(requirement, text):
    assert not _found(key_terms(requirement), text)
    assert not evidence_in_resume(requirement, text)


def test_ci_cd_spellings_match():
    terms = key_terms("CI/CD pipelines")
    assert _found(terms, "Built CI CD pipelines in Jenkins") == terms
