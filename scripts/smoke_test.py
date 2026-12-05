"""Check every feature and every sign-in role against a running ResumeMatch.

Needs the site (or the API) running, with an index and Ollama:

    python scripts/smoke_test.py                       # through the site, http://localhost:3100
    python scripts/smoke_test.py --base http://127.0.0.1:8000

Each check prints PASS or FAIL with a short note and its time; the script
exits 1 if any check failed. Model output varies between runs, so feature
checks look at the shape of a reply (statuses, citations, a header), not at
its wording. The resumes come from eval/resumes/ (synthetic people).
"""

import argparse
import io
import json
import os
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import requests
from docx import Document

RESUMES = Path("eval/resumes")
PASSWORD = os.environ.get("DEMO_PASSWORD", "resumematch-demo")
ACCOUNTS = {role: f"{role}@example.com" for role in ("seeker", "advisor", "recruiter", "admin")}
JOB_TEXT = """Senior Backend Engineer. We build payment services for online stores.
Requirements: 5+ years of experience with Java and Spring Boot. Experience with Kafka or RabbitMQ.
Experience with PostgreSQL and Redis. Experience with Docker and Kubernetes on AWS.
Preferred: experience with Terraform and observability tools such as Prometheus and Grafana.
Bachelor's degree in Computer Science or a related field."""

results: list[tuple[str, bool, str, float]] = []


def check(name: str, fn) -> object:
    """Run one check; fn returns (ok, note, value). Exceptions count as a failure."""
    start = time.time()
    try:
        ok, note, value = fn()
    except Exception as err:  # noqa: BLE001 - a smoke test reports every failure and goes on
        ok, note, value = False, f"{type(err).__name__}: {err}", None
    seconds = time.time() - start
    results.append((name, ok, note, seconds))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  ({seconds:.1f} s)  {note}", flush=True)
    return value


def session(base: str, role: str) -> requests.Session:
    s = requests.Session()
    r = s.post(f"{base}/api/auth/login", json={"email": ACCOUNTS[role], "password": PASSWORD})
    r.raise_for_status()
    return s


def code(r: requests.Response) -> str:
    try:
        return r.json()["detail"]["code"]
    except (ValueError, KeyError, TypeError):
        return ""


def upload(path: Path) -> dict:
    return {"file": (path.name, path.read_bytes())}


def revised_resume(text: str, folder: Path) -> Path:
    """The resume as a Word file with one added line, for the version comparison."""
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    doc.add_paragraph("Ran services on Kubernetes and provisioned AWS infrastructure with Terraform.")
    path = folder / "revised.docx"
    doc.save(path)
    return path


def not_a_resume(folder: Path) -> Path:
    doc = Document()
    doc.add_paragraph("Banana bread. Mix three ripe bananas with melted butter, sugar, one egg and flour. "
                      "Bake for one hour at 350 degrees, then let it cool before slicing. " * 3)
    path = folder / "recipe.docx"
    doc.save(path)
    return path


def run(base: str) -> None:
    folder = Path(tempfile.mkdtemp(prefix="smoke-"))

    # --- Public endpoints and sign-in -------------------------------------------------
    check("health reports no problems", lambda: (
        (h := requests.get(f"{base}/api/health").json())["ok"], f"{h['postings']:,} postings indexed", h))
    check("demo accounts are listed", lambda: (
        len(requests.get(f"{base}/api/auth/demo-accounts").json()["accounts"]) == 4, "4 accounts", None))
    check("guest assistant answers without sign-in", lambda: (
        bool((r := requests.post(f"{base}/api/assistant/guest", json={"message": "what is this?"})).ok and r.json()),
        f"HTTP {r.status_code}", None))
    check("a wrong password is refused", lambda: (
        (r := requests.post(f"{base}/api/auth/login", json={"email": ACCOUNTS["seeker"], "password": "nope"})
         ).status_code == 401, f"HTTP {r.status_code}", None))
    check("signed-out requests are refused", lambda: (
        (r := requests.get(f"{base}/api/filter-options")).status_code == 401, f"HTTP {r.status_code}", None))

    # --- Who may call what --------------------------------------------------------
    # An empty form reaches the role check first: 403 means the role is refused,
    # 422 means it was let through (and the missing fields were then refused).
    gated = {"analyze": ("post", "/api/analyze", {"seeker", "advisor", "admin"}),
             "compare": ("post", "/api/compare", {"seeker", "advisor", "admin"}),
             "tailor": ("post", "/api/tailor", {"seeker", "advisor", "admin"}),
             "rank": ("post", "/api/rank", {"recruiter", "admin"}),
             "admin overview": ("get", "/api/admin/overview", {"admin"})}
    sessions = {}
    for role in ACCOUNTS:
        s = sessions[role] = check(f"{role} signs in", lambda role=role: (
            (s := session(base, role)).get(f"{base}/api/auth/me").json()["user"]["role"] == role, "", s))
        if s is None:
            continue
        for label, (method, path, allowed) in gated.items():
            def gate(s=s, method=method, path=path, allowed=allowed, role=role):
                r = s.request(method, f"{base}{path}")
                expected = (200, 422) if role in allowed else (403,)
                return r.status_code in expected, f"HTTP {r.status_code}", None
            check(f"{role}: {label} {'allowed' if role in allowed else 'refused'}", gate)
        check(f"{role}: search filters load", lambda s=s: (
            (r := s.get(f"{base}/api/filter-options")).ok, f"HTTP {r.status_code}", None))

    seeker, advisor, recruiter, admin = (sessions.get(r) for r in ("seeker", "advisor", "recruiter", "admin"))

    # --- Job seeker: the report and everything built on it ---------------------------------
    def analyze(s, path, **form):
        r = s.post(f"{base}/api/analyze", files=upload(path), data={"correction": "true", **form}, timeout=600)
        if not r.ok:
            return False, f"HTTP {r.status_code} {code(r)}", None
        rep = r.json()
        reqs = [q for j in rep["jobs"] for q in j["requirements"]]
        cited = [q for q in reqs if q.get("met") and q.get("resume_quote")]
        statuses = sorted({q["status"] for q in reqs})
        # "spans" locate each quote in the resume as written, ignoring case,
        # punctuation and line breaks (the rule the claim checks use). A shown
        # quote without a span would be text the resume doesn't contain.
        missing = [q for q in cited if not q.get("spans")]
        filtered = not form or bool(rep.get("filters") and rep["filters"]["applied"])
        ok = len(rep["jobs"]) > 0 and not missing and filtered
        note = (f"{len(rep['jobs'])} postings, {len(reqs)} requirements ({', '.join(statuses) or 'none'}), "
                f"{len(cited) - len(missing)} of {len(cited)} quotes located in the resume, "
                f"{len(rep['how']['rejected'])} claims removed by the checks")
        if form:
            note += f"; filters: {(rep.get('filters') or {}).get('applied')}"
        if missing:
            note += "; not located: " + "; ".join(repr(q["resume_quote"]) for q in missing)
        return ok, note, rep

    report = check("seeker: analyze a PDF resume (01 backend)", lambda: analyze(
        seeker, RESUMES / "01_backend_java_engineer.pdf")) if seeker else None

    if report:
        job = report["jobs"][0]
        evidence = [{"requirement": q["text"], "resume_quote": q["resume_quote"]}
                    for q in job["requirements"] if q.get("met") and q.get("resume_quote")]

        check("seeker: open a cited posting", lambda: (
            (r := seeker.get(f"{base}/api/posting/{job['job_id']}")).ok and bool(r.json()["chunks"]),
            f"{job['title']}, {len(r.json()['chunks'])} sections", None))

        def bullets():
            r = seeker.post(f"{base}/api/tailor", timeout=600, json={
                "kind": "bullets", "job_id": job["job_id"], "resume_text": report["resume_text"]})
            b = r.json() if r.ok else {}
            return r.ok, f"HTTP {r.status_code}; {len(b.get('shown', []))} shown, {len(b.get('rejected', []))} left out", None
        check("seeker: bullet rewrites", bullets)

        def letter():
            r = seeker.post(f"{base}/api/tailor", timeout=600, json={
                "kind": "letter", "job_id": job["job_id"], "resume_text": report["resume_text"], "evidence": evidence})
            if not r.ok:
                return False, f"HTTP {r.status_code} {code(r)}", None
            data = r.json()
            ok = bool(data["paragraphs"]) and data.get("header") and data["header"]["role"]
            return ok, f"{sum(map(len, data['paragraphs']))} sentences, header for {data['header']['role']!r}", data
        drafted = check("seeker: cover letter with header", letter)

        if drafted:
            def pdf():
                paragraphs = [" ".join(s["text"] for s in p) for p in drafted["paragraphs"]]
                r = seeker.post(f"{base}/api/letter-pdf", json={"header": drafted["header"], "paragraphs": paragraphs})
                ok = r.ok and r.content.startswith(b"%PDF-")
                return ok, f"HTTP {r.status_code}, {len(r.content):,} bytes, {r.headers.get('content-disposition')}", None
            check("seeker: cover letter PDF download", pdf)

        def prep():
            reqs = [{"text": q["text"], "resume_quote": q["resume_quote"] if q.get("met") else None,
                     "credential": q.get("credential", False)} for q in job["requirements"]]
            r = seeker.post(f"{base}/api/interview", timeout=600, json={
                "job_id": job["job_id"], "resume_text": report["resume_text"], "requirements": reqs})
            data = r.json() if r.ok else {}
            ok = r.ok and bool(data.get("items") or data.get("general"))
            return ok, f"HTTP {r.status_code}; {len(data.get('items', []))} questions, {data.get('templates')} templates", None
        check("seeker: interview prep", prep)

        def compare():
            jobs = [{"job_id": j["job_id"], "title": j["title"], "company": j["company"],
                     "requirements": [q["text"] for q in j["requirements"]]} for j in report["jobs"]]
            r = seeker.post(f"{base}/api/compare", files=upload(revised_resume(report["resume_text"], folder)),
                            data={"old_resume_text": report["resume_text"], "jobs": json.dumps(jobs)})
            data = r.json() if r.ok else {}
            return r.ok and "summary" in data, f"HTTP {r.status_code} {code(r)}; {data.get('summary', '')}", None
        check("seeker: compare two versions", compare)

        chat_jobs = [{"job_id": j["job_id"], "title": j["title"], "company": j["company"],
                      "closest": j["job_id"] == report.get("best_job_id"),
                      "requirements": [{"text": q["text"], "status": q["status"],
                                        "resume_quote": q["resume_quote"] if q.get("met") else None,
                                        "soft": q.get("soft", False)} for q in j["requirements"]]}
                     for j in report["jobs"]]

        def chat():
            r = seeker.post(f"{base}/api/chat", timeout=600, json={
                "question": "Which requirements of my closest match am I missing?",
                "resume_text": report["resume_text"], "jobs": chat_jobs})
            data = r.json() if r.ok else {}
            return r.ok, f"HTTP {r.status_code} {code(r)}; keys {sorted(data)[:6]}", None
        check("seeker: chat about the report", chat)

        def assistant():
            r = seeker.post(f"{base}/api/assistant", timeout=600, json={
                "message": "what should I learn first?", "resume_text": report["resume_text"], "jobs": chat_jobs})
            data = r.json() if r.ok else {}
            return r.ok and "kind" in data, f"HTTP {r.status_code} {code(r)}; kind {data.get('kind')!r}", None
        check("seeker: assistant after a report", assistant)

        check("seeker: filters narrow the search (remote only)", lambda: analyze(
            seeker, RESUMES / "07_devops_sre_kubernetes.pdf", remote_only="true"))

    if seeker:
        def role_report(with_file: bool):
            files = upload(RESUMES / "06_data_engineer_spark.pdf") if with_file else None
            r = seeker.post(f"{base}/api/role-report", data={"role": "data engineer"}, files=files, timeout=600)
            data = r.json() if r.ok else {}
            return r.ok, f"HTTP {r.status_code} {code(r)}; {data.get('matched')} postings matched", None
        check("seeker: explore a role", lambda: role_report(False))
        check("seeker: explore a role with a resume", lambda: role_report(True))

        check("seeker: a file that isn't a resume is refused", lambda: (
            (r := seeker.post(f"{base}/api/analyze", files=upload(not_a_resume(folder)))).status_code == 422,
            f"HTTP {r.status_code} {code(r)}", None))
        check("seeker: a wrong file type is refused", lambda: (
            (r := seeker.post(f"{base}/api/analyze", files={"file": ("resume.txt", b"plain text")})).status_code == 415,
            f"HTTP {r.status_code} {code(r)}", None))

    # --- Career advisor: a Word resume outside IT ------------------------------------
    if advisor:
        check("advisor: analyze a Word resume (nurse)", lambda: analyze(advisor, RESUMES / "nurse.docx"))
        check("advisor: analyze a resume with typos (12 sysadmin)", lambda: analyze(
            advisor, RESUMES / "12_sysadmin_helpdesk_typos.docx"))

    # --- Recruiter: ranking, blind and named -----------------------------------------
    if recruiter:
        names = ["01_backend_java_engineer.pdf", "06_data_engineer_spark.docx", "16_high_school_teacher.pdf"]

        def rank(blind: bool, as_zip: bool):
            if as_zip:
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as z:
                    for n in names:
                        z.write(RESUMES / n, n)
                files = [("files", ("candidates.zip", buf.getvalue()))]
            else:
                files = [("files", (n, (RESUMES / n).read_bytes())) for n in names]
            r = recruiter.post(f"{base}/api/rank", data={"job_text": JOB_TEXT, "blind": str(blind).lower()},
                               files=files, timeout=600)
            if not r.ok:
                return False, f"HTTP {r.status_code} {code(r)}", None
            ranked = r.json()["candidates"]
            # "identity" is sent on purpose so the recruiter can reveal names after
            # ranking (the page hides it in blind mode); everything else is shown.
            shown = json.dumps([{k: v for k, v in c.items() if k != "identity"} for c in ranked])
            words = {w for c in ranked for w in (c["identity"]["name"] or "").split() if len(w) > 2} | {"example.com"}
            leaked = blind and any(w in shown for w in words)
            labels = [c["label"] for c in ranked]
            return len(ranked) == 3 and not leaked, f"{', '.join(labels)}; names in shown text: {leaked}", None
        check("recruiter: blind ranking of 3 resumes", lambda: rank(True, False))
        check("recruiter: named ranking from a .zip", lambda: rank(False, True))
        check("recruiter: explore a role", lambda: (
            (r := recruiter.post(f"{base}/api/role-report", data={"role": "backend engineer"}, timeout=600)).ok,
            f"HTTP {r.status_code} {code(r)}", None))

    # --- Admin --------------------------------------------------------------------
    if admin:
        check("admin: overview lists accounts and sign-ins", lambda: (
            (d := admin.get(f"{base}/api/admin/overview").json())["accounts"] and d["recent_sign_ins"] is not None,
            f"{len(d['accounts'])} accounts, {len(d['recent_sign_ins'])} recent sign-ins, {d['postings']:,} postings", None))

    if seeker:
        def logout():
            seeker.post(f"{base}/api/auth/logout")
            r = seeker.get(f"{base}/api/auth/me")
            return r.status_code == 401, f"HTTP {r.status_code} after sign-out", None
        check("seeker: sign out ends the session", logout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="http://localhost:3100", help="site or API address")
    args = parser.parse_args()
    run(args.base.rstrip("/"))
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
