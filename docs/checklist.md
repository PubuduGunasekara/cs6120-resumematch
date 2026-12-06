# Feature and role checklist

Every feature and every sign-in role, checked against a running app (Phase 4 in
[CONTRIBUTING.md](../CONTRIBUTING.md)). Rerun it after a change that touches the API, sign-in or the
site.

## How to check

Start Ollama, the API and the site (see the README), then:

```bash
.venv/bin/python scripts/smoke_test.py
```

It signs in as each role through the site's `/api` proxy, checks who may call what, runs each
feature on resumes from `eval/resumes/`, and exits 1 if any check fails. Model output varies between
runs, so it checks the shape of each reply (statuses, quotes located in the resume, a letter header),
not its wording. `--base http://127.0.0.1:8000` checks the API alone.

The pages themselves were also opened in Chrome for each role: sign-in, every page in the sidebar,
the locked message on pages a role can't use, a cover letter drafted and downloaded, the blind ranking
before and after "Reveal names". That pass was driven by a Playwright script kept outside the
repository, since Playwright is not a project dependency.

## Last run

2026-12-05, commit `aa0f56a` (branch `ishan/feature-checklist`), Apple M4, Ollama 0.40.19,
`llama3.2:3b`, the 2,000-posting sample index. `scripts/smoke_test.py`: 54 of 54 checks passed. The
Chrome pass found no failed requests and no page errors; the only console message was the expected
401 from `/api/auth/me` on the sign-in page before signing in.

### Who may use what

From the smoke test: an allowed role gets past the role check (HTTP 200, or 422 for the empty test
request), a refused role gets 403. The sidebar and the locked-page message matched in Chrome.

| Feature | Job seeker | Career advisor | Recruiter | Admin |
|---|---|---|---|---|
| Resume check, matches, resume evidence | yes | yes | no | yes |
| Tailoring: resume edits, cover letter and PDF, interview prep | yes | yes | no | yes |
| Compare two versions | yes | yes | no | yes |
| Chat about the report | yes | yes | no | yes |
| Explore a role | yes | yes | yes | yes |
| Rank candidates | no | no | yes | yes |
| Admin overview | no | no | no | yes |
| Assistant | yes | yes | yes | yes |

### Features

Times are single requests from the smoke test run above.

| Feature | Checked with | Result |
|---|---|---|
| Sign-in, wrong password, sign-out | all four demo accounts | Wrong password 401; signed-out requests 401; session ends on sign-out |
| Resume check, PDF | 01 backend engineer | 5 postings, 13 requirements, 5 of 5 shown quotes located in the resume; 23.0 s |
| Resume check, Word, outside IT | nurse.docx (advisor) | 5 postings, 12 requirements, 1 of 1 quotes located; 20.1 s |
| Resume check with typos | 12 sysadmin (advisor) | 5 postings, 9 requirements, 1 of 1 quotes located; 19.4 s |
| Search filters | 07 SRE, remote only | Filter applied ("Remote only"); 15.0 s |
| Cited posting page | first match of resume 01 | Full posting text, cited passage highlighted (Chrome) |
| Resume edits | resume 01, closest match | 4 shown, 2 left out by the checks; 8.7 s |
| Cover letter | resume 01, closest match | Header from the resume and posting, greeting, sign-off; 14.5 s |
| Cover letter PDF | the letter above | `cover-letter-golden-technology.pdf`, downloaded from the page in Chrome |
| Interview prep | resume 01, closest match | 4 questions, 0 templates; 3.0 s |
| Compare versions | resume 01 and a revision with one added line | Summary returned; 0.1 s |
| Chat about the report | "Which requirements of my closest match am I missing?" | HTTP 200 with answer and sources fields; 2.0 s |
| Assistant | signed out, and after a report | Guest help; after a report, routed to the report questions (`qa`) |
| Explore a role | "data engineer", with and without resume 06 | 10 postings matched on the sample index |
| Refused uploads | a recipe as .docx; a .txt file | 422 `not_resume`; 415 `wrong_type` |
| Blind ranking | resumes 01, 06, 16 against a backend job | Labeled Candidate 1 to 3; no candidate name in the shown text; names appear only after "Reveal names" (Chrome) |
| Named ranking from a .zip | the same three resumes in one .zip | 3 ranked; 3.5 s |
| Admin overview | admin | 4 accounts, recent sign-ins, 2,000 postings |

## Run on the live demo

2026-12-05, the public address http://104.196.9.231, commit `241ad87` on the demo VM (Tesla T4,
Docker, Ollama 0.40.15, `llama3.2:3b`), the full index (107,528 postings). `scripts/smoke_test.py
--base http://104.196.9.231` from a laptop: 54 of 54 checks passed. Full output, with the cold-start
and two-user checks, is in `eval/runs/deploy-checks-2026-12-05.txt`; the VM is described in
[deployment.md](deployment.md).

What differs from the laptop run above:

| Feature | Result on the live demo |
|---|---|
| Resume check, PDF (01) | 5 postings, 18 requirements, 8 of 8 shown quotes located in the resume; 13.2 s |
| Resume check, Word (nurse) | 5 postings, 7 requirements, all not found (17 claims removed by the checks); 12.8 s |
| Resume check with typos (12) | 5 postings, 10 requirements, not found or partly shown; 21.1 s |
| Search filters (07, remote only) | Filter applied; 113.1 s in the smoke test, 10.7 s when repeated |
| Explore a role ("data engineer") | 331 postings matched; 23.5 s the first time, 1.8 s with a resume right after |
| Cover letter PDF | `cover-letter-nlb-services.pdf` for the closest match, Lead Java Developer at NLB Services |
| Admin overview | 107,528 postings |

The nurse and sysadmin reports showed no "shown" requirement in this run: the checks removed 17 and
14 of the model's claims. Results vary between runs (see "Seen, not changed" below and the open
issues in [design.md](design.md)).

## Found and fixed

- The cover letter had no header on the page although the code built one: `/api/tailor` now returns
  it and the page, the copied text and the PDF show it.
- The cover letter could only be copied: it now downloads as a PDF (`/api/letter-pdf`).
- The model sometimes ends the letter with its own "Sincerely, <name>." The letter is now signed once,
  by code, with the name from the resume.
- The recruiter's assistant said up to 10 resumes; the limit is 25. A test now ties the two together.
- The browser's tab icon request returned 404 (and was redirected to sign-in): the site now has an
  icon that loads before sign-in.
- Found while deploying: #16 had been merged into its base branch, `ishan/cover-letter-pdf`, after
  #15 merged, so the icon, the assistant fix and these checks never reached `main`. #19 carried the
  same commits to `main`.

## Seen, not changed

For the owners of these areas to decide on:

- Resume 12 (sysadmin with typos): in one run the model quoted posting sentences as resume text
  ("Manage and maintain the Windows operating system environment..."), so the checks removed those
  claims and the closest match showed no requirements. The checks behaved as designed (they fail
  toward "not found"); the report was thin. Requirement extraction, Chidvilash.
- Resume 01: "Spring Cloud" was marked shown from a quote about Spring Boot, because the check needs
  one shared key term ("spring"). This is the open issue "checks prove a quote is real and shares a
  term, not that it is relevant" in [design.md](design.md). Claim verification, Chidvilash.
- The blind ranking response carries each candidate's name in `identity` so the page can reveal it
  later; the page hides it in blind mode. Anyone reading the raw response sees it. Blind ranking,
  Pubudu.
