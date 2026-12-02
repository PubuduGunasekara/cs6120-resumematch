# Contributing

How the three of us work on this repository. Every task belongs to one person, and each person
commits their own work so the history shows who did what.

## Team and ownership

From the approved proposal. `.github/CODEOWNERS` maps these areas to files, so GitHub asks the
right person to review each pull request.

| Person | GitHub | Owns |
|---|---|---|
| Pubudu Gunasekara | [@PubuduGunasekara](https://github.com/PubuduGunasekara) | Retrieval, indexing, filters, role exploration, blind ranking and redaction; evaluation set and script; repository and CI |
| Chidvilash Yeccharla | [@chidvilash333](https://github.com/chidvilash333) | Requirement extraction, claim verification and entailment, bullet rewrites, cover letters, interview questions; Ollama serving on the GPU |
| Ishan Gupta | [@ishangupta4](https://github.com/ishangupta4) | Resume parsing, validation, section splitting, spelling correction, version comparison, the assistant; FastAPI, sign-in, Next.js, Docker, Google Cloud deployment |

If a change has to touch someone else's area, say so in the pull request and ask that person to
review it.

## Order of work

The professor's feedback sets the order:

1. Make the core end-to-end retrieval and verification pipeline solid before auth roles or
   secondary workflows.
2. Watch latency on the GCP GPU when many requirements are checked at once.
3. Make exact and fuzzy matching tolerate punctuation and formatting differences from PDF and Word
   parsing (hyphenation at line breaks, ligatures, curly quotes, bullets, extra spaces, "Node.js"
   vs "NodeJS", "CI/CD" vs "CI CD").

| Phase | Work | Owner |
|---|---|---|
| 0 | Setup: code, tests, README, CI, this file, local run, feature checklist | Pubudu |
| 1 | Normalize parsed resume text before matching | Ishan |
| 1 | Use the normalized text in the exact and fuzzy claim checks | Chidvilash |
| 1 | Tests from real parsing artifacts, showing matches dropped before and kept after | Ishan and Chidvilash |
| 1 | Evaluation set and script: precision@5, nDCG@10, claim precision and recall | Pubudu |
| 2 | Latency per resume and per requirement count on the GCP GPU; one batched call vs several smaller calls | Chidvilash and Ishan |
| 3 | Cover letter header (name, contact line, date, company, role) and PDF download | Chidvilash (content), Ishan (download) |
| 4 | Confirm each secondary feature and auth role works; fix what is broken | Split evenly |
| Final | README with measured results, GCP demo, final report | All |

## Branches

- `main` is always green and deployable. Nobody pushes to it directly after the first commit.
- One branch per task, named `owner/short-topic` with a lowercase first name:
  `pubudu/eval-script`, `chidvilash/normalized-claim-checks`, `ishan/pdf-text-normalization`.
- Keep a branch small enough to review in one sitting. Split large work into several pull
  requests.
- Before opening a pull request, update your branch from `main`:

```bash
git fetch origin
```

```bash
git merge origin/main
```

## Commits

- Commit your own work from your own machine, under your own name and GitHub email.
- One logical change per commit. The subject line says what the change does, in the imperative,
  under about 72 characters: "Normalize ligatures and curly quotes in parsed resume text".
- No AI co-author or attribution lines in commits or pull requests.
- Never commit `.env`, real resumes, the dataset, `chroma_db/` or anything in `data/`. Real
  resumes for local testing go in `eval/private/`, which git ignores.

## Pull requests

1. Push your branch and open a pull request into `main`.
2. In the description: what changed, why, how you checked it (commands and their output), and
   which phase item it covers.
3. CI must pass: `ruff check src tests scripts`, `pytest -q`, and `npx tsc --noEmit` in `web/`.
4. At least one approval from a teammate other than the author. The code owner of the files
   touched should be one of the reviewers.
5. The author merges after approval, with "Squash and merge" unless the commits are worth keeping
   separately. Delete the branch after merging.

Reviewers: check that the change does what the description says, that tests cover it, and that
any number in docs comes from a command or file in the repo.

## Checks before pushing

```bash
make lint
```

```bash
make test
```

```bash
cd web && npx tsc --noEmit
```

No unit test needs Ollama, the dataset or the embedding model. Anything that does (evaluation,
benchmarks) is a script under `scripts/`, run by hand, with its output recorded in the pull request.

## Writing rules

For docs, commit messages, pull requests and the final report:

- No em dashes, no emojis, no superlatives.
- Every number comes from a command we ran or a file already in the repo, and says which. If a
  result has not been measured, write "not measured".
- Results go in the Results table in `docs/design.md` with the command, hardware, sample and date.
