# Evaluation

How we measure retrieval and the claim checks. The script is `scripts/evaluate.py`; the metric
functions are in `src/resumematch/evaluation/metrics.py`.

- `resumes/`: synthetic test resumes (see `resumes/MANIFEST.md`). No real person's resume goes
  here; real resumes for local testing go in `eval/private/`, which git ignores.
- `labels/retrieval.csv`: relevance grades for (resume, posting) pairs, shared by every retrieval
  run.
- `runs/`: one file per run, named by its `--tag`. Claims runs carry their own labels, because
  every model run proposes different claims.

Results for the writeup come from runs on the **full index**, not the 2,000-posting sample.

## Retrieval: precision@5 and nDCG@10

```bash
python scripts/evaluate.py retrieval --tag baseline
```

This ranks 10 postings per resume with the app's own retrieval code (`pipeline.retrieve_postings`)
and adds every new (resume, posting) pair to `labels/retrieval.csv` with an empty `grade`. Fill in
the grades, then score:

```bash
python scripts/evaluate.py score-retrieval eval/runs/retrieval-baseline.csv
```

A later run (after a change) reuses the grades already given and only adds the new pairs.

### Grading a posting (0, 1 or 2)

Read the resume and the posting (the `excerpt` column, or the full posting at
`/posting/<job_id>` in the app). Ask: would this person reasonably apply for this job?

| Grade | Meaning | Examples for a mid-level backend Java engineer |
|---|---|---|
| 2 | Same role family and a level the person could apply for | Backend engineer, Java developer, platform engineer |
| 1 | Related role, or the right role at a clearly wrong level | Full-stack engineer, data engineer, principal architect |
| 0 | Unrelated | Nurse, sales, marketing, mechanical engineer |

- Grade the posting, not the company or the location.
- The file is sorted by resume and job id, not by rank, so you can't see where a posting
  ranked. Keep it that way while grading.
- For the control resumes (15 marketing, 16 teacher), software postings are 0.
- If unsure between two grades, pick the lower one and add nothing else to the row.

precision@5 counts grades 1 and 2 as relevant. nDCG@10 uses gain 2^grade - 1, with the ideal
order taken from every graded posting for that resume (from any run).

## Claims: precision before and after the checks

Needs a running Ollama:

```bash
python scripts/evaluate.py claims --tag baseline
```

This writes every claim the model proposed to `runs/claims-baseline.csv`, both the ones the checks
passed (`passed` = 1, shown to the user) and the ones they rejected (`passed` = 0, with the
`issue`). Fill in `label` for every row, then score:

```bash
python scripts/evaluate.py score-claims eval/runs/claims-baseline.csv
```

### Labeling a claim (1 or 0)

Label the claim itself, whether or not the checks passed it.

- `claimed_as` = **matched** (the model says the resume shows the requirement): 1 if the posting
  asks for it (`posting_sentence`) **and** the resume really shows it (`resume_evidence`, or
  anywhere in the resume). 0 otherwise, including when the quote is about something else.
- `claimed_as` = **missing** (the model says the resume doesn't show it): 1 if the posting asks
  for it **and** the resume does not show it. 0 if the resume does show it, or if it isn't a real
  requirement (an employer benefit, a company slogan).

The scores:

- **Model precision**: correct share of everything the model proposed, before the checks.
- **Shown precision**: correct share of what the user sees, after the checks. This is the number
  for "does the system show false claims".
- **Check recall**: share of the model's correct claims that the checks let through. Correct
  claims the checks rejected are the cost of the checks.

These measure the claims the model proposed. They don't measure requirements the model never
proposed; that would need every requirement of every posting labeled by hand.

## Who labels what

Each person labels the rows for their resumes, in a PR of their own:

| Person | Resumes |
|---|---|
| Pubudu | 01 to 07 |
| Chidvilash | 08 to 14 |
| Ishan | 15, 16, 17, accountant, mecheng, nurse |
