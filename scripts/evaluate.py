"""Evaluates retrieval and the claim checks against labels written by the team.

Retrieval (no model needed, only the index):
    python scripts/evaluate.py retrieval --tag baseline
        Ranks 10 postings per resume with the app's own retrieval code and
        writes eval/runs/retrieval-baseline.csv. Any (resume, posting) pair
        not yet in eval/labels/retrieval.csv is added there with an empty
        grade for the team to fill in (0, 1 or 2; see eval/README.md).
    python scripts/evaluate.py score-retrieval eval/runs/retrieval-baseline.csv
        precision@5 and nDCG@10 per resume and on average.

Claims (needs the index and a running Ollama):
    python scripts/evaluate.py claims --tag baseline
        Runs the full pipeline and writes every claim the model proposed,
        shown or rejected by the checks, to eval/runs/claims-baseline.csv
        with an empty label column (1 = correct, 0 = not).
    python scripts/evaluate.py score-claims eval/runs/claims-baseline.csv
        Model precision before the checks, precision of what is shown, and
        how many correct claims the checks let through.

Default resumes: every PDF in eval/resumes/, plus the Word files there that
have no PDF version.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from resumematch.evaluation.metrics import claim_scores, ndcg_at_k, precision_at_k
from resumematch.generation.gap_analysis import _found, key_terms
from resumematch.generation.job_report import requirement_excerpt
from resumematch.pipeline import (
    indexed_postings,
    load_config,
    resolve_persist_dir,
    retrieve_postings,
    run_pipeline,
    validate_resume,
)
from resumematch.preprocess.redact import redact_contacts
from resumematch.retrieval.vector_store import VectorStore

RESUME_DIR = Path("eval/resumes")
LABELS = Path("eval/labels/retrieval.csv")
RUNS = Path("eval/runs")
VOCAB = Path("data/processed/domain_vocab.json")
DETAILS = Path("data/processed/posting_details.json")
LABEL_FIELDS = ["resume", "job_id", "grade", "title", "company", "excerpt"]
RUN_FIELDS = ["resume", "rank", "job_id", "title", "company"]
CLAIM_FIELDS = ["resume", "job_id", "title", "claimed_as", "passed", "issue", "requirement",
                "resume_evidence", "posting_sentence", "label"]
EXCERPT_WORDS = 60
# The git call in _provenance forks after the tokenizer has run, which
# makes huggingface/tokenizers print a warning; the script is single-threaded.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def default_resumes() -> list[Path]:
    pdfs = sorted(RESUME_DIR.glob("*.pdf"))
    stems = {p.stem for p in pdfs}
    return pdfs + sorted(p for p in RESUME_DIR.glob("*.docx") if p.stem not in stems)


def _load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _excerpt(text: str, words: int = EXCERPT_WORDS) -> str:
    """Short, contact-free text for a labels file that goes into git."""
    cut = text.split()
    return redact_contacts(" ".join(cut[:words]) + (" ..." if len(cut) > words else ""))


def _asking_sentence(requirement: str, excerpt: str) -> str:
    """The sentence of the cited excerpt that shares the most key terms with
    the requirement, so a labeler sees what the posting actually asks for."""
    terms = key_terms(requirement)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n+", excerpt) if s.strip()]
    if not sentences:
        return ""
    best = max(sentences, key=lambda s: len(_found(terms, s)) if terms else 0)
    return _excerpt(best, words=40)


def _provenance(store_dir: str) -> str:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    return (f"date {date.today().isoformat()}, commit {commit or 'unknown'}, "
            f"index {indexed_postings(store_dir) or 'unknown'} postings at {store_dir}")


def cmd_retrieval(args) -> None:
    config = load_config()
    store_dir = resolve_persist_dir(config)
    store = VectorStore(persist_dir=store_dir)
    if store.count() == 0:
        sys.exit(f"The index at {store_dir} is empty. Build it or run `make sample-index` first.")
    vocab = _load_json(VOCAB)
    resumes = [Path(p) for p in args.resumes] or default_resumes()

    labels = _read_csv(LABELS) if LABELS.exists() else []
    known = {(r["resume"], r["job_id"]) for r in labels}
    run_rows, added, seconds = [], 0, []
    for path in resumes:
        text, _signals = validate_resume(str(path), allow_unusual=True)
        start = time.perf_counter()
        retrieved, _sections, _corrections = retrieve_postings(
            text, config, store, domain_vocabulary=vocab, apply_correction=not args.no_correction, top_k=args.k)
        seconds.append(time.perf_counter() - start)
        for rank, posting in enumerate(retrieved, 1):
            run_rows.append({"resume": path.name, "rank": rank, "job_id": posting["job_id"],
                             "title": posting["title"], "company": posting.get("company_name") or ""})
            if (path.name, posting["job_id"]) not in known:
                chunks = store.get_posting_chunks(posting["job_id"]) or [posting]
                labels.append({"resume": path.name, "job_id": posting["job_id"], "grade": "",
                               "title": posting["title"], "company": posting.get("company_name") or "",
                               "excerpt": _excerpt(" ".join(c["text"] for c in requirement_excerpt(chunks)))})
                known.add((path.name, posting["job_id"]))
                added += 1
        print(f"{path.name}: {len(retrieved)} postings in {seconds[-1]:.2f} s")

    run_file = RUNS / f"retrieval-{args.tag}.csv"
    _write_csv(run_file, RUN_FIELDS, run_rows)
    labels.sort(key=lambda r: (r["resume"], r["job_id"]))
    _write_csv(LABELS, LABEL_FIELDS, labels)
    print(f"\n{_provenance(store_dir)}")
    print(f"Wrote {run_file} ({len(resumes)} resumes). {added} new pairs added to {LABELS} for grading.")
    print(f"Retrieval time per resume: mean {mean(seconds):.2f} s, max {max(seconds):.2f} s")
    score_retrieval(run_file)


def score_retrieval(run_file: Path, k_precision: int = 5, k_ndcg: int = 10) -> None:
    run = _read_csv(run_file)
    labels = _read_csv(LABELS) if LABELS.exists() else []
    grade = {(r["resume"], r["job_id"]): int(r["grade"]) for r in labels if r["grade"].strip() != ""}
    pool: dict[str, list[int]] = {}
    for (resume, _job), g in grade.items():
        pool.setdefault(resume, []).append(g)

    ranked: dict[str, list[tuple[int, str]]] = {}
    for row in run:
        ranked.setdefault(row["resume"], []).append((int(row["rank"]), row["job_id"]))

    scored, skipped = [], []
    for resume, rows in sorted(ranked.items()):
        jobs = [job for _rank, job in sorted(rows)][:k_ndcg]
        if any((resume, job) not in grade for job in jobs):
            skipped.append(resume)
            continue
        grades = [grade[(resume, job)] for job in jobs]
        scored.append((resume, precision_at_k(grades, k_precision), precision_at_k(grades, k_precision, threshold=2),
                       ndcg_at_k(grades, pool[resume], k_ndcg)))

    if skipped:
        print(f"\nNot scored, top {k_ndcg} not fully graded in {LABELS}: {', '.join(skipped)}")
    if not scored:
        print("No resume is fully graded yet.")
        return
    print(f"\n{'resume':45} P@{k_precision}   P@{k_precision}=2 nDCG@{k_ndcg}")
    for resume, p, strict, n in scored:
        print(f"{resume:45} {p:.2f}   {strict:.2f}   {n:.3f}")
    print(f"{'mean over ' + str(len(scored)) + ' resumes':45} {mean(s[1] for s in scored):.2f}   "
          f"{mean(s[2] for s in scored):.2f}   {mean(s[3] for s in scored):.3f}")
    print(f"(P@{k_precision}: grade 1 or 2 counts as relevant; P@{k_precision}=2: grade 2 only; "
          "nDCG ideal order from all graded postings per resume)")


def cmd_claims(args) -> None:
    load_dotenv()
    config = load_config()
    store_dir = resolve_persist_dir(config)
    vocab, details = _load_json(VOCAB), _load_json(DETAILS) or {}
    resumes = [Path(p) for p in args.resumes] or default_resumes()
    rows, seconds = [], []
    for path in resumes:
        start = time.perf_counter()
        try:
            result = run_pipeline(str(path), domain_vocabulary=vocab, details=details, allow_unusual=True)
        except Exception as error:  # noqa: BLE001 - report and continue with the next resume
            print(f"{path.name}: failed ({type(error).__name__}: {error})")
            continue
        seconds.append(time.perf_counter() - start)
        analysis = result.report.analysis
        if analysis is None:
            print(f"{path.name}: no analysis returned")
            continue
        titles = {p["job_id"]: p["title"] for p in result.retrieved}
        claims = [(c, True) for c in analysis.matched + analysis.missing] + [(c, False) for c in analysis.unverified]
        for claim, passed in claims:
            rows.append({
                "resume": path.name, "job_id": claim.job_id, "title": titles.get(claim.job_id, ""),
                "claimed_as": claim.claimed_as, "passed": int(passed), "issue": claim.issue or "",
                "requirement": claim.requirement, "resume_evidence": claim.resume_evidence or "",
                "posting_sentence": _asking_sentence(claim.requirement, claim.supporting_excerpt), "label": "",
            })
        print(f"{path.name}: {len(claims)} claims ({sum(p for _, p in claims)} shown) in {seconds[-1]:.1f} s")

    run_file = RUNS / f"claims-{args.tag}.csv"
    _write_csv(run_file, CLAIM_FIELDS, rows)
    print(f"\n{_provenance(store_dir)}, model {os.environ.get('OLLAMA_MODEL', 'llama3.2:3b')}")
    print(f"Wrote {run_file}: {len(rows)} claims to label (1 = correct, 0 = not; see eval/README.md).")
    if seconds:
        print(f"Pipeline time per resume: mean {mean(seconds):.1f} s, max {max(seconds):.1f} s")


def score_claims(run_file: Path) -> None:
    rows = _read_csv(run_file)
    labeled = [r for r in rows if r["label"].strip() != ""]
    if len(labeled) < len(rows):
        print(f"{len(rows) - len(labeled)} of {len(rows)} claims are not labeled yet; scoring the {len(labeled)} that are.")
    if not labeled:
        return
    for name, subset in [("all claims", labeled)] + [
            (f'claimed "{kind}"', [r for r in labeled if r["claimed_as"] == kind]) for kind in ("matched", "missing")]:
        s = claim_scores([(r["passed"] == "1", int(r["label"])) for r in subset])
        fmt = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"\n{name}: {s.proposed} proposed, {s.passed} shown, {s.correct} labeled correct")
        print(f"  model precision (before checks) {fmt(s.model_precision)}")
        print(f"  shown precision (after checks)  {fmt(s.shown_precision)}")
        print(f"  check recall (correct claims let through) {fmt(s.check_recall)}; "
              f"{s.rejected_correct} correct claims rejected")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("retrieval", help="rank postings per resume and add new pairs to the labels file")
    r.add_argument("resumes", nargs="*")
    r.add_argument("--tag", default="baseline")
    r.add_argument("--k", type=int, default=10)
    r.add_argument("--no-correction", action="store_true", help="skip typo correction (for comparison)")
    sr = sub.add_parser("score-retrieval", help="precision@5 and nDCG@10 for a retrieval run")
    sr.add_argument("run_file", type=Path)
    c = sub.add_parser("claims", help="run the pipeline and write every proposed claim for labeling")
    c.add_argument("resumes", nargs="*")
    c.add_argument("--tag", default="baseline")
    sc = sub.add_parser("score-claims", help="claim precision and recall for a labeled claims run")
    sc.add_argument("run_file", type=Path)
    args = parser.parse_args()
    if args.command == "retrieval":
        cmd_retrieval(args)
    elif args.command == "score-retrieval":
        score_retrieval(args.run_file)
    elif args.command == "claims":
        cmd_claims(args)
    else:
        score_claims(args.run_file)


if __name__ == "__main__":
    main()
