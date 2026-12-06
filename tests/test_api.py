"""API contract tests with the pipeline faked (no Ollama, no index)."""

import pytest
from fastapi.testclient import TestClient

from resumematch.api import app as api
from resumematch.api import auth
from resumematch.generation.gap_analysis import CitedClaim, GapAnalysisResult
from resumematch.generation.job_report import JobAnalysis, JobReport, LearnItem, Requirement
from resumematch.pipeline import PipelineResult
from resumematch.preprocess.resume_sections import ResumeSection

RESUME = "Maria Delgado, RN\nACLS, BLS, PALS"


@pytest.fixture(autouse=True)
def signed_in():
    """These tests are about the endpoints, not sign-in (tests/test_auth.py):
    every request runs as the demo job seeker."""
    user = auth.DEMO_USERS["seeker@example.com"]
    api.app.dependency_overrides[api.ALL_ROLES] = lambda: user
    api.app.dependency_overrides[api.RESUME_CHECK_ROLES] = lambda: user
    yield
    api.app.dependency_overrides.clear()


def fake_result() -> PipelineResult:
    reqs = [Requirement("ACLS", True, "required", False, "ACLS, BLS", None),
            Requirement("Siemens NX", False, "preferred", False, None, None)]
    job = JobAnalysis(1, "7", "RN ICU", "Southcoast Health", "https://x/7", {"location": "New Bedford, MA"},
                      reqs, tier="best", reason="1 requirement not found on your resume yet.")
    rejected = CitedClaim("Child care", "7", None, "", None, claimed_as="missing",
                          issue="an employer benefit, not a requirement")
    analysis = GapAnalysisResult([], [], "", "{}", unverified=[rejected])
    report = JobReport([job], [LearnItem("Siemens NX", 1, False)], "Your closest match is RN ICU", "These are the 1 postings closest to your resume.",
                       best=job, analysis=analysis)
    return PipelineResult(gap_analysis=analysis, corrections=[], sections=[ResumeSection("SKILLS", RESUME)],
                          retrieved=[{"job_id": "7", "title": "RN ICU", "company_name": "Southcoast Health", "matched_sections": ["SKILLS"]}],
                          report=report, resume_text=RESUME)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "run_pipeline", lambda *a, **k: fake_result())
    return TestClient(api.app)


def test_analyze_returns_the_report(client):
    r = client.post("/api/analyze", files={"file": ("cv.docx", b"x")}, data={"correction": "true"})
    assert r.status_code == 200
    body = r.json()
    assert body["best_job_id"] == "7" and body["headline"] == "Your closest match is RN ICU"
    job = body["jobs"][0]
    assert [q["status"] for q in job["requirements"]] == ["shown", "not_found"]
    assert job["highlight"] == [[RESUME.index("ACLS"), RESUME.index("ACLS") + len("ACLS, BLS")]]
    assert body["how"]["rejected"] == [{"requirement": "Child care", "claimed_as": "missing",
                                        "issue": "an employer benefit, not a requirement",
                                        "job_id": "7", "title": "RN ICU"}]


def test_wrong_file_type_is_refused_plainly(client):
    r = client.post("/api/analyze", files={"file": ("cv.txt", b"x")})
    assert r.status_code == 415 and r.json()["detail"]["message"] == "Upload a PDF or Word (.docx) file."


def test_oversized_file_is_refused(client):
    r = client.post("/api/analyze", files={"file": ("cv.pdf", b"x" * (api.MAX_UPLOAD_BYTES + 1))})
    assert r.status_code == 413


def test_second_request_while_busy_gets_429(client):
    api._busy.acquire()
    try:
        r = client.post("/api/analyze", files={"file": ("cv.pdf", b"x")})
        assert r.status_code == 429
    finally:
        api._busy.release()


def test_rejection_is_structured_and_soft_ones_can_be_overridden(monkeypatch):
    from resumematch.ingest.validate import ResumeRejected
    seen = {}

    def pipeline(*a, allow_unusual=False, **k):
        seen["allow_unusual"] = allow_unusual
        if not allow_unusual:
            raise ResumeRejected("not_resume", "This doesn't look like a resume.", soft=True)
        return fake_result()

    monkeypatch.setattr(api, "run_pipeline", pipeline)
    client = TestClient(api.app)
    r = client.post("/api/analyze", files={"file": ("cv.pdf", b"%PDF-1.4")})
    assert r.status_code == 422
    assert r.json()["detail"] == {"code": "not_resume", "message": "This doesn't look like a resume.", "soft": True}
    r = client.post("/api/analyze", files={"file": ("cv.pdf", b"%PDF-1.4")}, data={"allow_unusual": "true"})
    assert r.status_code == 200 and seen["allow_unusual"] is True


def test_unexpected_error_is_a_plain_message_not_a_trace(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internal detail")
    monkeypatch.setattr(api, "run_pipeline", boom)
    r = TestClient(api.app).post("/api/analyze", files={"file": ("cv.pdf", b"%PDF-1.4")})
    assert r.status_code == 500 and r.json()["detail"]["code"] == "internal"
    assert "secret" not in r.text


def test_empty_file_is_refused(client):
    r = client.post("/api/analyze", files={"file": ("cv.pdf", b"")})
    assert r.status_code == 400 and r.json()["detail"]["code"] == "empty"


def test_unexpected_error_never_logs_its_message(monkeypatch, caplog):
    # An exception message can quote the resume; the log gets type and stack only.
    resume_text = "Maria Delgado, maria.delgado.rn@example.com, ICU nurse"

    def boom(*a, **k):
        raise RuntimeError(resume_text)  # message built from data, as in real failures
    monkeypatch.setattr(api, "run_pipeline", boom)
    with caplog.at_level("ERROR", logger="resumematch.api"):
        TestClient(api.app).post("/api/analyze", files={"file": ("cv.pdf", b"%PDF-1.4")})
    logged = caplog.text
    assert "RuntimeError" in logged and "boom" in logged      # still debuggable
    assert "Maria" not in logged and "example.com" not in logged


def test_report_and_health_use_the_index_count(monkeypatch):
    monkeypatch.setattr(api, "run_pipeline", lambda *a, **k: fake_result())
    monkeypatch.setattr(api, "indexed_postings", lambda _dir: 2000)
    monkeypatch.setattr(api, "check", lambda *_a, **_k: [])
    c = TestClient(api.app)
    assert c.post("/api/analyze", files={"file": ("cv.docx", b"x")}).json()["total_postings"] == 2000
    assert c.get("/api/health").json()["postings"] == 2000


def _fake_role_data(monkeypatch):
    from resumematch.market import role_profile as rp
    titles = {str(i): ["Data Engineer", "Co", f"https://x/{i}"] for i in range(20)}
    texts = {str(i): "Requirements: SQL and Airflow." for i in range(20)}

    class Store:
        def get_postings_text(self, ids):
            return {j: [{"text": texts[j], "section": "description"}] for j in ids}
    monkeypatch.setattr(api, "_role_data", lambda: (Store(), titles, {"postings": 100, "df": {}}))
    return rp


def test_role_suggestions(monkeypatch):
    _fake_role_data(monkeypatch)
    body = TestClient(api.app).get("/api/roles", params={"q": "data"}).json()
    assert body["suggestions"] == [{"title": "Data Engineer", "postings": 20}]


def test_role_report_without_and_with_resume(monkeypatch):
    _fake_role_data(monkeypatch)
    monkeypatch.setattr(api, "_resume_text", lambda *a: "I write SQL every day.")
    c = TestClient(api.app)
    body = c.post("/api/role-report", data={"role": "data engineer"}).json()
    assert body["role"] == "Data Engineer" and body["analyzed"] == 20 and body["with_resume"] is False
    assert {t["term"] for t in body["terms"]} >= {"SQL", "Airflow"}
    body = c.post("/api/role-report", data={"role": "data engineer"}, files={"file": ("cv.pdf", b"%PDF")}).json()
    shown = {t["term"]: t["shown"] for t in body["terms"]}
    assert shown["SQL"] is True and shown["Airflow"] is False and "Airflow" in body["summary"]


def test_role_report_needs_a_role(monkeypatch):
    _fake_role_data(monkeypatch)
    r = TestClient(api.app).post("/api/role-report", data={"role": " - "})
    assert r.status_code == 400 and r.json()["detail"]["code"] == "no_role"


def test_filters_reach_the_pipeline_and_come_back_in_the_report(monkeypatch):
    from resumematch.retrieval.filters import SearchFilters
    seen = {}

    def pipeline(*a, filters=None, indexed_ids=None, **k):
        seen["filters"], seen["indexed"] = filters, set(indexed_ids or [])
        result = fake_result()
        result.filters, result.allowed_count = filters, 42
        return result
    monkeypatch.setattr(api, "run_pipeline", pipeline)
    monkeypatch.setattr(api, "_role_data", lambda: (None, {"7": ["RN", None, None]}, {}))
    body = TestClient(api.app).post("/api/analyze", files={"file": ("cv.docx", b"x")},
                                    data={"remote_only": "true", "states": "MA", "min_salary": "70000"}).json()
    assert seen["filters"] == SearchFilters(True, ("MA",), (), (), 70000) and seen["indexed"] == {"7"}
    assert body["filters"]["applied"] == "Remote only; MA; at least $70,000 a year" and body["filters"]["postings"] == 42


def test_no_filters_means_no_filter_block(client):
    body = client.post("/api/analyze", files={"file": ("cv.docx", b"x")}).json()
    assert body["filters"] is None


def test_filters_that_match_nothing_are_a_plain_422(monkeypatch):
    from resumematch.pipeline import NoPostingsMatch

    def pipeline(*a, **k):
        raise NoPostingsMatch("x")
    monkeypatch.setattr(api, "run_pipeline", pipeline)
    monkeypatch.setattr(api, "_role_data", lambda: (None, {}, {}))
    r = TestClient(api.app).post("/api/analyze", files={"file": ("cv.docx", b"x")}, data={"remote_only": "true"})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "no_matching_postings"


def test_role_report_applies_filters(monkeypatch):
    _fake_role_data(monkeypatch)
    details = {str(i): {"remote": i < 16, "location": "Boston, MA", "work_type": "Full-time"} for i in range(20)}
    monkeypatch.setattr(api, "_load_json", lambda path: details if "details" in path else None)
    c = TestClient(api.app)
    body = c.post("/api/role-report", data={"role": "data engineer", "remote_only": "true"}).json()
    assert body["matched"] == 16 and body["filters"]["applied"] == "Remote only"
    r = c.post("/api/role-report", data={"role": "data engineer", "work_types": "Contract"})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "no_matching_postings"


def _fake_tailor_store(monkeypatch, chunks):
    class Store:
        def __init__(self, *a, **k):
            pass

        def get_posting_chunks(self, job_id):
            return chunks
    monkeypatch.setattr(api, "VectorStore", Store)


def test_tailor_bullets_returns_shown_and_rejected(monkeypatch):
    from resumematch.generation.tailor import Rewrite, TailorResult
    _fake_tailor_store(monkeypatch, [{"text": "Kafka required.", "title": "RN ICU", "company_name": "Acme", "section": "description"}])
    result = TailorResult("bullets", rewrites=[Rewrite("a b c", "x y z", "Kafka"), Rewrite("a", "b", "c", issue="adds b")])
    monkeypatch.setattr(api.tailor, "suggest_rewrites", lambda *a: result)
    body = TestClient(api.app).post("/api/tailor", json={"kind": "bullets", "job_id": "7", "resume_text": RESUME}).json()
    assert body["shown"] == [{"original": "a b c", "text": "x y z", "requirement": "Kafka"}]
    assert body["rejected"][0]["issue"] == "adds b" and body["message"] is None


def test_tailor_letter_cites_evidence_and_passes_it_on(monkeypatch):
    from resumematch.generation.tailor import Evidence, LetterSentence, TailorResult
    _fake_tailor_store(monkeypatch, [{"text": "ACLS required.", "title": "RN ICU", "company_name": "Acme", "section": "description"}])
    seen = {}

    def draft(resume, title, company, req, evidence, client):
        seen["evidence"] = evidence
        return TailorResult("letter", evidence=evidence, sentences=[
            LetterSentence("I am applying.", 1, 0), LetterSentence("I hold ACLS.", 2, 1)])
    monkeypatch.setattr(api.tailor, "draft_letter", draft)
    body = TestClient(api.app).post("/api/tailor", json={
        "kind": "letter", "job_id": "7", "resume_text": RESUME,
        "evidence": [{"requirement": "ACLS", "resume_quote": "ACLS, BLS"}]}).json()
    assert seen["evidence"] == [Evidence("ACLS", "ACLS, BLS")]
    assert body["paragraphs"][1] == [{"text": "I hold ACLS.", "resume_quote": "ACLS, BLS", "requirement": "ACLS"}]


def test_tailor_letter_returns_the_header_built_in_code(monkeypatch):
    from resumematch.generation.tailor import LetterHeader, TailorResult
    _fake_tailor_store(monkeypatch, [{"text": "ACLS required.", "title": "RN ICU", "company_name": "Acme", "section": "description"}])
    header = LetterHeader("Maria Delgado", "maria@example.com", "December 5, 2026", "Acme", "RN ICU")
    monkeypatch.setattr(api.tailor, "draft_letter", lambda *a: TailorResult("letter", header=header))
    body = TestClient(api.app).post("/api/tailor", json={"kind": "letter", "job_id": "7", "resume_text": RESUME}).json()
    assert body["header"] == {"name": "Maria Delgado", "contact": "maria@example.com", "date_text": "December 5, 2026",
                              "company": "Acme", "role": "RN ICU"}
    assert body["message"].startswith("Nothing on this resume")


def test_letter_pdf_returns_the_letter_as_a_download():
    header = {"name": "Maria Delgado", "contact": "maria@example.com", "date_text": "December 5, 2026",
              "company": "Southcoast Health", "role": "RN ICU"}
    r = TestClient(api.app).post("/api/letter-pdf", json={"header": header, "paragraphs": ["I hold ACLS.", " "]})
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"] == 'attachment; filename="cover-letter-southcoast-health.pdf"'
    assert r.content.startswith(b"%PDF-")


def test_letter_pdf_refuses_an_empty_or_oversized_letter():
    c = TestClient(api.app)
    r = c.post("/api/letter-pdf", json={"paragraphs": [" "]})
    assert r.status_code == 400 and r.json()["detail"]["code"] == "no_letter"
    r = c.post("/api/letter-pdf", json={"paragraphs": ["word " * 3000]})
    assert r.status_code == 400 and r.json()["detail"]["code"] == "letter_too_long"


def test_tailor_refuses_bad_requests(monkeypatch):
    _fake_tailor_store(monkeypatch, [])
    c = TestClient(api.app)
    assert c.post("/api/tailor", json={"kind": "poem", "job_id": "7", "resume_text": RESUME}).status_code == 400
    assert c.post("/api/tailor", json={"kind": "letter", "job_id": "7", "resume_text": " "}).status_code == 400
    assert c.post("/api/tailor", json={"kind": "letter", "job_id": "7", "resume_text": RESUME}).status_code == 404


def test_interview_returns_questions_with_hints(monkeypatch):
    from resumematch.generation.interview import InterviewPrep, PrepItem
    _fake_tailor_store(monkeypatch, [{"text": "ACLS required.", "title": "RN ICU", "company_name": "Acme", "section": "description"}])
    seen = {}

    def prepare(resume, title, company, req_text, reqs, client):
        seen["reqs"] = reqs
        return InterviewPrep([PrepItem("ACLS", "shown", resume_quote="ACLS, BLS", question="Tell me about ACLS?"),
                              PrepItem("ECMO", "not_found", question="Your ECMO experience?", generated=False, issue="x")],
                             [PrepItem("About the role", "general", question="Why us?")])
    monkeypatch.setattr(api.interview, "prepare", prepare)
    body = TestClient(api.app).post("/api/interview", json={
        "job_id": "7", "resume_text": RESUME, "requirements": [{"text": "ACLS", "resume_quote": "ACLS, BLS"}]}).json()
    assert seen["reqs"][0].text == "ACLS" and seen["reqs"][0].resume_quote == "ACLS, BLS"
    assert body["items"][0]["hint"].startswith('Draw on: "ACLS, BLS"') and body["templates"] == 1
    assert body["general"][0]["question"] == "Why us?" and body["message"] is None


def test_interview_with_nothing_checkable_says_so(monkeypatch):
    from resumematch.generation.interview import InterviewPrep
    _fake_tailor_store(monkeypatch, [{"text": "x", "title": "T", "company_name": None, "section": "description"}])
    monkeypatch.setattr(api.interview, "prepare", lambda *a: InterviewPrep([], []))
    body = TestClient(api.app).post("/api/interview", json={"job_id": "7", "resume_text": RESUME}).json()
    assert body["items"] == [] and "nothing to prepare" in body["message"]


def test_compare_reports_changes_between_versions(monkeypatch):
    import json as _json
    monkeypatch.setattr(api, "_resume_text", lambda *a: "Maria Delgado, RN\nCertifications: ACLS, BLS, PALS\nECMO support.")
    jobs = [{"job_id": "7", "title": "RN ICU", "company": "Acme", "requirements": ["ACLS certification", "ECMO experience"]}]
    body = TestClient(api.app).post("/api/compare", files={"file": ("v2.pdf", b"%PDF")},
                                    data={"old_resume_text": RESUME, "jobs": _json.dumps(jobs)}).json()
    assert (body["shown_before"], body["shown_after"]) == (1, 2)
    assert body["jobs"][0]["changes"] == [{"requirement": "ECMO experience", "before": "Not found", "after": "Shown",
                                           "better": True, "evidence": "ECMO support."}]
    assert body["summary"] == "Your revised resume shows 2 of 2 requirements in this posting, up from 1."


def test_compare_refuses_bad_input(client):
    r = client.post("/api/compare", files={"file": ("v2.pdf", b"%PDF")}, data={"old_resume_text": RESUME, "jobs": "{"})
    assert r.status_code == 400 and r.json()["detail"]["code"] == "bad_jobs"
    r = client.post("/api/compare", files={"file": ("v2.txt", b"x")}, data={"old_resume_text": RESUME, "jobs": "[]"})
    assert r.status_code == 415


def _as(role):
    user = auth.DEMO_USERS[f"{role}@example.com"]
    api.app.dependency_overrides[api.RECRUIT_ROLES] = lambda: user


JOB = ("Senior Backend Engineer\n\nRequirements:\n- 5+ years of Java experience\n- Kafka in production\n\n"
       "Preferred qualifications:\n- Kubernetes\n\nWe build payment systems for banks and want people who own "
       "their services end to end, from design to on-call.")


def test_rank_orders_candidates_and_blinds_names(monkeypatch):
    from resumematch.recruit.rank import JobRequirement
    _as("recruiter")
    texts = {"ana.pdf": "Ana Silva\nJava services on Kafka. Ana led on-call.\nKubernetes.", "ben.pdf": "Ben Okoro\nPython."}
    monkeypatch.setattr(api, "_resume_text", lambda suffix, data, allow_unusual: texts[data.decode()])
    monkeypatch.setattr(api.recruit, "extract_requirements", lambda job, client: [
        JobRequirement("Java experience", "required"), JobRequirement("Kafka", "required"),
        JobRequirement("Kubernetes", "preferred"), JobRequirement("Rust", "unspecified", issue="not in the job description")])
    body = TestClient(api.app).post("/api/rank", data={"job_text": JOB, "blind": "true"},
                                    files=[("files", ("ben.pdf", b"ben.pdf")), ("files", ("ana.pdf", b"ana.pdf"))]).json()
    first, second = body["candidates"]
    assert first["label"] == "Candidate 1" and first["identity"]["file"] == "ana.pdf"
    assert first["counts"]["required"] == {"shown": 2, "total": 2} and second["counts"]["required"]["shown"] == 0
    evidence = [c["evidence"] for c in first["checklist"] if c["evidence"]]
    assert evidence and all("Ana" not in e for e in evidence)
    assert body["requirements"][3]["issue"] == "not in the job description"


def test_rank_reports_unreadable_files_without_failing_the_rest(monkeypatch):
    from resumematch.recruit.rank import JobRequirement
    _as("admin")
    monkeypatch.setattr(api, "_resume_text", lambda *a, **k: "Ana Silva\nKafka.")
    monkeypatch.setattr(api.recruit, "extract_requirements", lambda job, client: [JobRequirement("Kafka", "required")])
    body = TestClient(api.app).post("/api/rank", data={"job_text": JOB, "blind": "true"},
                                    files=[("files", ("a.pdf", b"x")), ("files", ("notes.txt", b"x"))]).json()
    assert len(body["candidates"]) == 1 and body["failed"] == [{"file": "File 2", "message": "Upload a PDF or Word (.docx) file."}]


def test_rank_input_limits(monkeypatch):
    _as("recruiter")
    c = TestClient(api.app)
    assert c.post("/api/rank", data={"job_text": "too short"}, files=[("files", ("a.pdf", b"x"))]).json()["detail"]["code"] == "bad_job"
    many = [("files", (f"{i}.pdf", b"x")) for i in range(api.MAX_CANDIDATES + 1)]
    assert c.post("/api/rank", data={"job_text": JOB}, files=many).json()["detail"]["code"] == "bad_files"


def _zip(entries: dict[str, bytes]) -> bytes:
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_rank_unpacks_zip_files_alongside_single_uploads(monkeypatch):
    from resumematch.recruit.rank import JobRequirement
    _as("recruiter")
    texts = {b"ana": "Ana Silva\nKafka and Java.", b"ben": "Ben Okoro\nKafka.", b"cy": "Cy Park\nPython."}
    monkeypatch.setattr(api, "_resume_text", lambda suffix, data, allow_unusual: texts[data])
    monkeypatch.setattr(api.recruit, "extract_requirements", lambda job, client: [
        JobRequirement("Kafka", "required"), JobRequirement("Java", "required")])
    archive = _zip({"batch/ben.docx": b"ben", "batch/cy.pdf": b"cy", "batch/notes.txt": b"x",
                    "__MACOSX/batch/._ben.docx": b"x", "batch/.DS_Store": b"x"})
    body = TestClient(api.app).post("/api/rank", data={"job_text": JOB, "blind": "false"}, files=[
        ("files", ("ana.pdf", b"ana")), ("files", ("batch.zip", archive))]).json()
    assert [c["identity"]["file"] for c in body["candidates"]] == ["ana.pdf", "ben.docx", "cy.pdf"]
    assert body["failed"] == [{"file": "notes.txt", "message": "Not a PDF or Word (.docx) file."}]


def test_rank_reports_a_broken_zip_and_counts_resumes_inside_zips(monkeypatch):
    from resumematch.recruit.rank import JobRequirement
    _as("recruiter")
    monkeypatch.setattr(api, "_resume_text", lambda *a, **k: "Ana Silva\nKafka.")
    monkeypatch.setattr(api.recruit, "extract_requirements", lambda job, client: [JobRequirement("Kafka", "required")])
    c = TestClient(api.app)
    body = c.post("/api/rank", data={"job_text": JOB, "blind": "true"},
                  files=[("files", ("a.pdf", b"x")), ("files", ("broken.zip", b"not a zip"))]).json()
    assert body["failed"] == [{"file": "File 2", "message": "That .zip file couldn't be opened."}]
    too_many = _zip({f"{i}.pdf": b"x" for i in range(api.MAX_CANDIDATES + 1)})
    r = c.post("/api/rank", data={"job_text": JOB}, files=[("files", ("all.zip", too_many))])
    assert r.status_code == 400 and f"found {api.MAX_CANDIDATES + 1}" in r.json()["detail"]["message"]


def test_zip_reads_are_capped_by_the_real_size(monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    out = dict(api._zip_resumes("a.zip", _zip({"big.pdf": b"x" * 11, "ok.pdf": b"x" * 5, "empty.pdf": b""})))
    assert out == {"big.pdf": "That file is over 5 MB.", "ok.pdf": b"xxxxx", "empty.pdf": "That file is empty."}


def _chat_setup(monkeypatch, answer):
    _fake_tailor_store(monkeypatch, [{"text": "ACLS required for this unit.", "title": "RN ICU", "company_name": "Acme",
                                      "section": "description", "job_posting_url": "https://x/7"}])
    monkeypatch.setattr(api, "_embedder", lambda: type("E", (), {"embed": staticmethod(lambda texts: [[1.0] for _ in texts])})())
    seen = {}

    def fake(question, resume, postings, client, embed, search=None, history=None):
        seen.update(question=question, postings=postings, history=history)
        return answer
    monkeypatch.setattr(api.ask, "answer", fake)
    return seen


def test_chat_returns_checked_sentences_with_their_sources(monkeypatch):
    from resumematch.chat.ask import ChatAnswer, Piece, Sentence
    pieces = [Piece(1, "resume", "Your resume", "ACLS, BLS, PALS"),
              Piece(2, "check", "Posting 1", "shown on your resume: ACLS.", "https://x/7", "RN ICU at Acme"),
              Piece(3, "posting", "Posting 1", "unused", "https://x/7", "RN ICU at Acme")]
    seen = _chat_setup(monkeypatch, ChatAnswer(
        [Sentence("Your resume lists ACLS.", [1, 2]), Sentence("It needs Epic.", [3], issue="mentions Epic")], pieces))
    body = TestClient(api.app).post("/api/chat", json={
        "question": "  Do I have   ACLS? ", "resume_text": RESUME,
        "jobs": [{"job_id": "7", "closest": True, "requirements": [
            {"text": "ACLS", "status": "shown", "resume_quote": "ACLS, BLS"},
            {"text": "ECMO", "status": "shown", "resume_quote": "ECMO for 3 years"},      # quote not in the resume
            {"text": "Teamwork", "status": "not_found", "soft": True}]}],
        "history": [{"question": "q1", "answer": "a1"}, {"question": "q2", "answer": "a2"}]}).json()
    assert seen["question"] == "Do I have ACLS?" and seen["history"] == [("q2", "a2")]
    post = seen["postings"][0]
    assert post.closest and post.label == "RN ICU at Acme"
    assert post.checks == [("ACLS", "shown", "ACLS, BLS"), ("ECMO", "not_found", None)]
    assert body["answer"] == [{"text": "Your resume lists ACLS.", "sources": [1, 2]}]
    assert [s["label"] for s in body["sources"]] == ["Your resume", "RN ICU at Acme, report check"]
    assert body["removed"] == [{"text": "It needs Epic.", "issue": "mentions Epic"}] and body["message"] is None


def test_chat_no_answer_and_bad_input(monkeypatch):
    from resumematch.chat.ask import NO_ANSWER, ChatAnswer
    _chat_setup(monkeypatch, ChatAnswer([], [], no_answer=True))
    c = TestClient(api.app)
    assert c.post("/api/chat", json={"question": "What about ECMO?", "resume_text": RESUME}).json()["message"] == NO_ANSWER
    assert c.post("/api/chat", json={"question": "a", "resume_text": RESUME}).json()["detail"]["code"] == "bad_question"
    assert c.post("/api/chat", json={"question": "x" * 500, "resume_text": RESUME}).status_code == 400


class FakePostingStore:
    """get_posting_chunks as VectorStore returns it: description chunks first,
    each repeating the end of the previous one."""

    def __init__(self, chunks, total=10):
        self.chunks, self.total = chunks, total

    def get_posting_chunks(self, job_id):
        return [c for c in self.chunks if c["job_id"] == job_id]

    def count(self):
        return self.total


def _chunk(text, section="description", job_id="42"):
    return {"text": text, "section": section, "job_id": job_id, "title": "Data Engineer",
            "company_name": "Acme", "job_posting_url": "https://www.linkedin.com/jobs/view/42", "distance": None}


def test_posting_returns_the_full_text_once_per_section(monkeypatch):
    store = FakePostingStore([_chunk("We build pipelines. You know Spark."),
                              _chunk("You know Spark. You use Airflow daily."),
                              _chunk("Spark, Airflow, dbt", section="skills_desc")])
    monkeypatch.setattr(api, "_posting_store", lambda: store)
    r = TestClient(api.app).get("/api/posting/42")
    assert r.status_code == 200
    assert r.json() == {
        "job_id": "42", "title": "Data Engineer", "company": "Acme",
        "url": "https://www.linkedin.com/jobs/view/42",
        "chunks": [{"section": "description", "text": "We build pipelines. You know Spark. You use Airflow daily."},
                   {"section": "skills_desc", "text": "Spark, Airflow, dbt"}],
    }


def test_posting_not_in_the_index_is_404(monkeypatch):
    monkeypatch.setattr(api, "_posting_store", lambda: FakePostingStore([_chunk("x")]))
    client = TestClient(api.app)
    assert client.get("/api/posting/999").json()["detail"]["code"] == "no_posting"
    assert client.get("/api/posting/999").status_code == 404
    assert client.get("/api/posting/not-a-number").status_code == 404


def test_posting_without_an_index_is_503(monkeypatch):
    monkeypatch.setattr(api, "_posting_store", lambda: FakePostingStore([], total=0))
    r = TestClient(api.app).get("/api/posting/42")
    assert r.status_code == 503 and r.json()["detail"]["code"] == "no_index"
