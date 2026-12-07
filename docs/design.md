# Design

This document describes the system: what each part does and why it was built that way. Measured
results go in the Results section at the end, and each one names the command or file it comes from.

## What it does

ResumeMatch takes a resume (PDF or Word), finds the five closest job postings in the public LinkedIn
Job Postings dataset (Kaggle `arshkon/linkedin-job-postings`, version 13), and reports which of
their requirements the resume shows, partly shows or doesn't show. A local language model proposes
requirements; code checks every one against the resume and the posting it cites before it is shown.

The resume is the query and the postings are the indexed documents. That gives a large, real corpus
to search and a citation for every claim, since each posting has a `job_posting_url`.

## Architecture

Mermaid sources for the diagrams are in `docs/diagrams/`.

### Offline: building the index

`scripts/build_index.py`, run once.

| Step | What happens | Module |
|---|---|---|
| Download | `kagglehub`, dataset pinned to version 13 | `ingest/job_postings_loader.py` |
| Clean | Skip postings with no description and exact duplicates (normalized description hash) | `ingest/job_postings_loader.py` |
| Boilerplate | A sentence repeated across many postings and companies, or matching legal wording, is removed unless it states a requirement | `preprocess/boilerplate.py` |
| Chunk | Whole sentences packed into chunks of up to 300 words with about 50 words of overlap; short skills lists folded into the description | `preprocess/chunker.py` |
| Embed and store | `BAAI/bge-small-en-v1.5` (384 dimensions) into ChromaDB with job ID, title, company and URL | `retrieval/embedder.py`, `retrieval/vector_store.py` |
| Side files | Typo vocabulary, boilerplate list, posting details; `BUILD_COMPLETE.json` written last | `scripts/build_index.py` |

### Per upload

| Step | What happens | Module |
|---|---|---|
| 1. Upload | Extension check in the browser and on the server; 5 MB limit; one analysis at a time | `api/app.py`, `web/app/page.tsx` |
| 2. Validate | Bytes match the extension; file opens; at least 40 words; at least 2 of 3 resume signals (headings, contact details, dated roles). The last check is a warning the user can override | `ingest/validate.py` |
| 3. Typo correction | Edit distance against the corpus vocabulary, with guard rails; used for the search only | `preprocess/query_correction.py` |
| 4. Sections | Split at headings, at most 480 tokens per section, fragments under 12 words merged | `preprocess/resume_sections.py` |
| 5. Search | 30 nearest chunks per section, reciprocal rank fusion per posting (k = 60), at most 2 postings per company, top 5 | `retrieval/fusion.py` |
| 6. Excerpts | All chunks of each posting, employer sentences removed, requirement sentences first, about 260 words each | `generation/job_report.py` |
| 7. Generate | One call to `llama3.2:3b`; JSON schema enforced; temperature 0.2; context 8,192 tokens; one retry | `generation/gap_analysis.py`, `generation/ollama_client.py` |
| 8. Check | Each claim checked against the cited posting and the resume (see below) | `generation/gap_analysis.py` |
| 9. Report | Claims grouped by posting; status, importance, credential and soft-skill flags; tiers; "what to work on" | `generation/job_report.py` |
| 10. Show | Report sent to the site; uploaded file deleted | `frontend/render.py`, `api/app.py`, `web/components/Report.tsx` |

### The claim checks

A claim is dropped, with the reason recorded, if it is vague or cut off, describes an employer
benefit or policy, is not mentioned by any retrieved posting, or (for a match) quotes text that is
not in the resume or doesn't mention the requirement. A gap is dropped if the resume contains all of
its key terms. If the cited posting doesn't mention a requirement but another retrieved posting
does, the citation is moved. Comparisons ignore case, punctuation and line breaks, fold plurals, and
use a short synonym list (for example "advanced cardiac life support" and "ACLS").

## Decisions

Each row is a design choice and the reason for it. Rows marked "to measure" get a result in this
repo during the evaluation and latency phases.

| Choice | Alternative | Reason | Status |
|---|---|---|---|
| Search the resume as sections of at most 480 tokens | Whole resume as one query | The embedder reads at most 512 tokens, so one query drops the rest of a long resume | To measure |
| Reciprocal rank fusion, k = 60 | None | Standard value; combines rankings without calibrating distances | Not compared against alternatives |
| HNSW search_ef 200, construction_ef 200 | ChromaDB defaults (search_ef 10) | The defaults miss true nearest chunks and can differ between processes | To measure |
| `llama3.2:3b` | `llama3.1:8b` | Smaller and faster; the 8B model can be compared on the GPU | To measure |
| JSON-schema constrained decoding | Text format with a format reminder and retry | Output always parses, so no retries for format | To measure |
| At most 2 postings per company | No cap | One employer or staffing agency can otherwise fill most of the top results | To measure |
| One pooled model call | One call per posting | Fewer calls, and requirements are compared across postings in one pass | Measured (Results): pooled is faster on the M4 and on a T4 with default Ollama; parallel calls per posting are faster on the T4 with `OLLAMA_NUM_PARALLEL=5` |
| Tiers from retrieval rank plus a credential gate | Share of requirements met | A share rule can call a close posting "not a match" when the model found few requirements | Design choice |
| Upload check on structure | Similarity to postings | Cover letters and job postings are made of job language and look similar to postings | Design choice |
| Benefits filtered in code | A prompt instruction | Code is deterministic and testable | Design choice |
| ChromaDB | FAISS | FAISS has no persistence or metadata storage | Not benchmarked |
| No RAG framework | LangChain, LlamaIndex | Each step is plain Python so it can be read and tested | Design choice |

## Configuration

`config.yaml` holds the tunable values: chunking (300 words, 50 overlap), retrieval (top 5
postings, 30 chunks per section, 2 per company), typo-correction guard rails (minimum word length 4,
two-letter edits from 8 letters), generation (temperature 0.2, 1,024 output tokens, 8,192 context)
and the report call (12 items per list, coverage line on, 1,536 output tokens). `.env` holds
machine-specific values: the Ollama address and model, the embedding model, the index path and the
Kaggle credentials.

## Interfaces

The Next.js site (`web/`) calls a FastAPI service (`api/app.py`) that wraps the pipeline. The site
is an app shell (`components/AppShell.tsx`): role-based sidebar, pages for Start, Matches, Resume
evidence, Tailor, Compare, Explore a role and Rank candidates, and an assistant in a floating panel
opened from a chat button in the bottom-right corner (`components/Assistant.tsx`,
`/api/assistant`). It opens by itself after sign-in, once per tab; on the login page it runs in
guest mode against the public `/api/assistant/guest`, which answers from
`chat/assistant.guest_reply` without a session or the model. The report, tailoring results and
conversation live in `lib/workspace.tsx` and sessionStorage, shared by every page and the
assistant, and cleared on sign-out. Each requirement carries its own resume span so the evidence
page can highlight one at a time. All text a user reads is produced in Python, and highlight
positions in the resume are computed in Python and sent to the page.

The role report (`market/role_profile.py`, `/api/role-report`, `web/app/role/`) reads every posting
whose title matches a role (whole words, plural allowed), extracts 1- to 4-word terms from their
requirement sentences, and keeps terms in at least 8% of those postings and at least 3 times as
frequent as in a fixed 3,000-posting background sample. Posting titles and background counts are
cached in `data/processed/` the first time; delete both files after rebuilding the index.

Search filters (`retrieval/filters.py`) come from `posting_details.json`, which is not in the
vector index. A filter becomes the set of passing job ids. `retrieve_for_resume` then asks ChromaDB
to search only that set when it has at most 2,500 postings (`EXACT_FILTER_LIMIT`), and otherwise
fetches 20 times `per_section_k` chunks and drops postings outside the set. The role report
intersects the set with the postings that match the title.

Tailoring (`generation/tailor.py`, `/api/tailor`) generates bullet rewrites or a cover letter for
one posting with a JSON schema, then checks each item in code. Rewrites may add only words already
on the resume, filler words, verb forms and a few generic nouns; technical words (inner capitals,
digits, mid-sentence capitals) must be in the bullet itself; numbers must be in the bullet; at least
half the bullet's content words must stay. Letter sentences may use numbers from the resume or the
posting and technical words from the resume, the job title or the company (posting names too, in
sentences that don't talk about experience); a sentence citing evidence must mention it. The
browser sends the resume text and the posting's verified matches back with the request, since
nothing is stored on the server, and the matches are checked again. Code arranges the letter
(opening, cited body, close) rather than the model. The header (name and contact line from the
resume's first lines, date, company, role without hiring terms such as "(W2 Only)"), the greeting
and the sign-off are also written by code (`tailor.letter_header`). `/api/letter-pdf`
(`frontend/letter_pdf.py`, fpdf2) typesets the letter the page shows as a US Letter PDF; it takes
the text back from the browser and generates nothing. The PDF core fonts cover Latin-1 only, so
characters outside it (a name in another script) print as "?".

Interview prep (`generation/interview.py`, `/api/interview`) takes the posting's requirements from
the report the browser has, recomputes each status against the resume text, and asks the model for
one question per requirement plus two about the role. Hints are written in Python from the verified
quote or the matching words. A question must end with "?", share a key term with its requirement
and name no tool outside the posting and resume; otherwise a template is used.

Version compare (`generation/compare.py`, `/api/compare`) keeps the report's postings and
requirements and checks both resume versions with one lexical rule: shown when one line (or two
consecutive lines) holds all key terms of a requirement with one or two of them, two thirds with
more; that line is the evidence. No search and no model, so it needs no busy lock.

Recruiter mode (`recruit/rank.py`, `recruit/blind.py`, `/api/rank`, `web/app/recruit/`) makes one
model call for the job's requirements, keeps those whose key terms are in a sentence of the
description, takes importance from the sentence cue or the heading above the best-matching line,
and stores that line as the text resumes are checked against when it has at most 14 words. Every
resume then goes through `generation/compare.check`, which ignores amounts ("5+"), accepts either
side of "or" and "/", and matches degrees on their field. Blind review redacts display text only.

Ask your report (`chat/ask.py`, `/api/chat`, `web/components/Chat.tsx`) builds numbered pieces for
each question: every report posting's verified checks and facts line, the 8 resume lines and
posting requirement passages closest to the question by embedding, and up to 3 passages from a
fresh index search for questions that reach past the report. Fit and facts questions are answered
by code from those pieces. A question whose best similarity is under 0.62 (`MIN_RELEVANCE`) and
whose key words appear in no piece is declined. Otherwise the model answers under a JSON schema and
each sentence is checked against the pieces it cites. The browser sends the resume text, the
report's postings and the previous turn with each question; nothing is stored.

The site requires sign-in (`api/auth.py`). Four fixed demo accounts, one per role (job seeker,
recruiter, career advisor, admin), share a password from `DEMO_PASSWORD`, kept only as a salted
scrypt hash. With `DEMO_PASSWORD_PUBLIC=1` (the default) the password is public: the README lists
it and `/api/auth/demo-accounts` returns it so the login page can fill it in. Sessions are an
HMAC-signed token (`SESSION_SECRET`) in an HttpOnly, SameSite=Lax cookie, valid 8 hours;
`COOKIE_SECURE=1` adds Secure for HTTPS. Every endpoint except `/api/health` names the roles it
allows, and the API enforces them; the site's middleware only redirects signed-out visitors to
`/login`, and the header hides pages a role can't open.

## Deployment

- **Laptop:** the API and site run natively or in Docker; Ollama runs natively to use the GPU.
- **Docker:** `docker-compose.local.yml` waits for Ollama, pulls the model if needed, reuses a
  complete index from the mounted `chroma_db/` and `data/processed/`, and otherwise builds one. It
  starts Ollama, the API (the Python image) and the Next.js site (`web/Dockerfile`), which is the
  only published port (3100) and proxies `/api/*` to the API.
- **Sample index:** `scripts/make_sample_index.py` builds a 2,000-posting index with contact details
  removed, plus CC BY-SA 4.0 license and attribution files; it is published as a release asset and
  installed by `scripts/fetch_sample_index.py`, which verifies its SHA-256.
- **GPU VM:** `docker-compose.gcp.yml` and `gcp/start.sh` create a GCP VM with an NVIDIA T4 GPU.
  The index is built locally and copied up so the VM only does inference. `gcp/stop.sh` stops it.
  It runs the same API and site services; set `SESSION_SECRET`, and `COOKIE_SECURE=1` once it is
  served over HTTPS. The public demo (http://104.196.9.231) adds `docker-compose.demo.yml`: site on
  port 80, `OLLAMA_NUM_PARALLEL=5`. Its setup, operation and measurements are in
  [deployment.md](deployment.md).

## Results

Filled in as the team measures them in this repo. Each entry names the command, hardware, sample
and date.

| What | Result | Hardware | Sample | Date | Source |
|---|---|---|---|---|---|
| Retrieval, precision@5 and nDCG@10 | Mean P@5 0.98 (grade 1 or 2 relevant), strict P@5 0.57 (grade 2 only), nDCG@10 0.893. Lowest nDCG@10: 13 IT business analyst 0.692, 06 data engineer 0.747, mecheng 0.773. Lowest strict P@5: 01 backend, 06 data engineer and mecheng, 0.20 each | Not recorded | All 20 test resumes, top 10 graded (200 pairs). Full index | Run 2026-12-01, grades 2026-12-03 and 2026-12-05 | `eval/runs/retrieval-baseline.csv`, `eval/labels/retrieval.csv` (`scripts/evaluate.py score-retrieval eval/runs/retrieval-baseline.csv`) |
| Claims, precision before and after the checks | All claims: model precision 0.32, shown precision 0.46, check recall 0.86 (19 correct claims rejected). Claimed "matched": 0.33 before the checks, 0.71 after, check recall 0.76. Claimed "missing": 0.30 before, 0.34 after, check recall 0.97 | Apple M4, 16 GB RAM, Ollama 0.40.19 | 425 claims proposed for all 20 test resumes (251 shown); full index (107,528 postings, 237,902 chunks); llama3.2:3b | 2026-12-05 | `eval/runs/claims-baseline.csv` (`scripts/evaluate.py claims --tag baseline`, then `score-claims`) |
| Time per resume on the full index | Mean 34.7 s, max 43.1 s (whole pipeline, one batched model call) | Apple M4, 16 GB RAM, Ollama 0.40.19 | The 20 test resumes, one run each, one user; full index | 2026-12-05 | `scripts/evaluate.py claims --tag baseline` output |
| Latency per resume, Apple M4 | Medians: batched 20.5 s, per-posting 29.5 s, parallel 28.3 s. Claims kept: 13, 15, 15. 0 of 165 model calls failed | Apple M4, 16 GB RAM, Ollama 0.40.19 | 5 resumes (01, 04, 12, accountant, nurse) x 3 rounds after 1 warm-up; 2,000-posting index (3,925 chunks); llama3.2:3b | 2026-12-05 | `eval/runs/latency-m4.csv` (`scripts/benchmark.py --modes batched per-posting parallel --runs 3 --csv`) |
| Latency per resume, T4, default Ollama | Medians: batched 13.2 s, per-posting 19.3 s, parallel 19.5 s. Claims kept: 12, 14, 15. 0 of 165 model calls failed | GCP n1-standard-4, Tesla T4 15 GB (driver 580.178.04), Ollama 0.40.21 | 5 resumes (01, 04, 12, accountant, nurse) x 3 rounds after 1 warm-up; 2,000-posting index (3,925 chunks); llama3.2:3b | 2026-12-05 | `eval/runs/latency-t4.csv`, `eval/runs/latency-t4-gpu.txt` |
| Latency per resume, T4, `OLLAMA_NUM_PARALLEL=5` | Medians: batched 12.3 s, parallel 9.0 s. Claims kept: 11, 14. 0 of 90 model calls failed | Same VM, Ollama server set to 5 parallel requests | 5 resumes (01, 04, 12, accountant, nurse) x 3 rounds after 1 warm-up; 2,000-posting index (3,925 chunks); llama3.2:3b; per-posting not run | 2026-12-05 | `eval/runs/latency-t4-par5.csv` (`--modes batched parallel`) |
| Latency per resume, T4, full index (the deployed demo) | Medians: batched 13.0 s (min 9.5, max 25.3), parallel 10.0 s (min 8.1, max 24.2). Claims proposed 24 and 30, kept 13 and 18. 0 of 15 batched and 0 of 75 parallel model calls failed | Demo VM: GCP n1-standard-4, Tesla T4 15 GB (driver 580.178.04), Docker; Ollama 0.40.15 container with `OLLAMA_NUM_PARALLEL=5`; API container with CPU-only PyTorch | 5 resumes (01, 04, 12, accountant, nurse) x 3 rounds after 1 warm-up; full index (107,528 postings, 237,902 chunks); llama3.2:3b | 2026-12-05 | `eval/runs/latency-t4-full.csv`, `eval/runs/latency-t4-full.json` (`scripts/benchmark.py ... --modes batched parallel --runs 3`, run in the `api` container) |
| Retrieval stages on the full index | Medians: validate and parse 0.062 s, typo correction 0.007 s, split 0.008 s, embed 0.397 s (CPU), search 0.290 s, excerpts 0.020 s; 0.78 s in all | As above | As above | 2026-12-05 | `scripts/benchmark.py` output, retrieval stages line |
| GPU load during the full-index run | Peak 96% utilization, 6,863 of 15,360 MiB, 65.4 W; mean utilization 66% over 47 readings | Tesla T4 | `nvidia-smi` every 10 s during the run above | 2026-12-05 | `eval/runs/latency-t4-full-gpu.csv` |
| Cold start of the deployed demo | First analysis after restarting the Ollama container (model not in GPU memory): 61.0 s. The next two: 13.7 s and 16.8 s | Demo VM, requests from a laptop to the public address | Resumes 01, 01, nurse | 2026-12-05 | `eval/runs/deploy-checks-2026-12-05.txt` |
| Two users at the same moment | The second request got HTTP 429 ("Another resume is being checked right now") in 0.4 s; the first finished in 11.6 s | As above | One seeker and one advisor session | 2026-12-05 | `eval/runs/deploy-checks-2026-12-05.txt` |
| Every feature and role on the public address | 54 of 54 checks passed | As above | `scripts/smoke_test.py --base http://104.196.9.231`, full index | 2026-12-05 | `eval/runs/deploy-checks-2026-12-05.txt` |
| Verified claims per second (median of each run's kept claims / total time) | M4 batched 0.60. T4 default batched 0.91. T4 with 5 slots: batched 0.96, parallel 1.65 | As above | As above | 2026-12-05 | `scripts/plot_latency.py` summary table; `docs/figures/latency_by_mode.png` |
| Time outside the model call | Retrieval stages (parse, typo correction, split, embed, search, excerpts) sum to 0.31 s on the M4 and 0.12 s on the T4 (medians) | As above | As above | 2026-12-05 | `scripts/benchmark.py` output, retrieval stages line |
| GPU load during parallel generation, 5 slots | 96% utilization, 64 of 70 W, 7.2 of 15.4 GB memory (Ollama 6.9 GB) | Tesla T4 | One `nvidia-smi` reading during the run | 2026-12-05 | `nvidia-smi` |

Notes on the latency runs. Retrieval runs once per round and the same excerpts go to every mode,
so modes differ only in how the model is called. per-posting and parallel ask each call for up to
3 items per list (12 items split over 5 postings, rounded up), an output budget of 30 claims
against 24 for batched. With that larger budget, parallel with 5 slots still finished first. With
the default server, parallel and per-posting took the same time, which shows the requests ran one
after another. All runs are one user at a time; several users would share the same slots. The
order of the modes rotates each round. `docs/figures/latency_vs_claims.png` plots generation time
against claims proposed for every run.

## Open issues

- Word checks miss equivalent terms outside the synonym list; a resume listing NetSuite shows
  "ERP system" as not found. They fail toward "not found", never toward a false match.
- Parsed PDF and Word text can differ from the posting by punctuation and formatting (hyphenation
  at line breaks, ligatures, curly quotes, bullets, "Node.js" vs "NodeJS"), which can drop good
  matches.
- The model finds only a few requirements for some postings, and results vary between runs.
- Search alone doesn't tell a pediatric posting from an adult one.
- Rank fusion lets several agreeing sections outvote one: a career changer's results follow their
  experience more than a new skills section.
- The vector search is approximate, so some true nearest chunks are missed.
- The checks raise the precision of "matched" claims (0.33 to 0.71) but barely change "missing"
  claims (0.30 to 0.34): most "not found" items shown are not real requirements (one option from
  an "or" list, a vague phrase, a company description) or are things the resume does show in other
  words. See the claims row in Results.
