# ResumeMatch

A grounded job-search workspace built on retrieval-augmented generation. CS 6120 (Natural
Language Processing), Northeastern University, final project.

A job seeker uploads a resume (PDF or Word) and gets the closest postings from the public
[LinkedIn Job Postings](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) dataset
(Kaggle `arshkon/linkedin-job-postings`, version 13). Each posting's requirements are marked shown,
partly shown or not found, with the resume sentence that supports each one. The model only
proposes; code checks every claim against the resume and the cited posting, and only claims that
pass are shown.

> Status: Phase 0 (setup). This README is a stub. Measured results will be added as we produce
> them; see [CONTRIBUTING.md](CONTRIBUTING.md) for the plan.

## Features

- Matching against the postings, with filters (remote, state, work type, level, minimum salary)
- Tailoring: bullet rewrites and a cover letter, checked against the resume
- Interview prep from a posting's requirements
- Comparing two versions of a resume
- Role exploration: what postings for a role ask for
- A chat assistant whose answers cite the report
- Recruiter blind ranking of several resumes against one job
- Sign-in with four roles: job seeker, career advisor, recruiter, admin

## Stack

Python, sentence-transformers (`BAAI/bge-small-en-v1.5`), ChromaDB (HNSW), Ollama (`llama3.2:3b`,
JSON-schema output), FastAPI, Next.js, Docker. The demo runs on a Google Cloud VM with an NVIDIA
GPU.

## Run it locally

Needs Python 3.11 or 3.12, Node 22, and [Ollama](https://ollama.com).

```bash
make setup
```

```bash
cp .env.example .env
```

```bash
ollama pull llama3.2:3b
```

Download the prebuilt sample index (2,000 postings, no Kaggle account needed). It comes from the
[`sample-index-v1`](https://github.com/PubuduGunasekara/cs6120-resumematch/releases/tag/sample-index-v1)
release; the script checks its SHA-256 before unpacking it into `chroma_db/` and `data/processed/`:

```bash
make sample-index
```

The sample index is for development. The demo and the evaluation use the full index, built from the
dataset with Kaggle credentials in `.env`:

```bash
.venv/bin/python scripts/build_index.py
```

`make index-small` builds a 2,000-posting index from the dataset instead of downloading one.

Start the API, then the site in a second terminal:

```bash
make api
```

```bash
make web
```

Open http://localhost:3100. The demo accounts are `seeker@example.com`, `advisor@example.com`,
`recruiter@example.com` and `admin@example.com`, all with the password `resumematch-demo` (set by
`DEMO_PASSWORD` in `.env`; the login page fills it in).

To run everything in Docker instead:

```bash
docker compose -f docker-compose.local.yml up --build
```

## Tests

```bash
make lint
```

```bash
make test
```

No unit test needs Ollama, the dataset or the embedding model.

## Docs

- [docs/design.md](docs/design.md): architecture, decisions, interfaces, results
- [docs/checklist.md](docs/checklist.md): every feature and role checked on a running app, and how to rerun it
- [CONTRIBUTING.md](CONTRIBUTING.md): branches, reviews, who owns what

## Team

Pubudu Gunasekara, Chidvilash Yeccharla, Ishan Gupta.

## License

Code: MIT, see [LICENSE](LICENSE). The job postings dataset is published on Kaggle under CC BY-SA
4.0 and is not included in this repository.
