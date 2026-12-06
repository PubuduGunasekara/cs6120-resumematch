"""scripts/evaluate.py: scoring reads the labels correctly, and nothing that
goes into git keeps contact details."""

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate  # noqa: E402


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_score_retrieval_skips_resumes_that_are_not_fully_graded(tmp_path, monkeypatch, capsys):
    labels = tmp_path / "labels.csv"
    monkeypatch.setattr(evaluate, "LABELS", labels)
    _write(labels, [
        {"resume": "a.pdf", "job_id": "1", "grade": "2", "title": "", "company": "", "excerpt": ""},
        {"resume": "a.pdf", "job_id": "2", "grade": "0", "title": "", "company": "", "excerpt": ""},
        {"resume": "b.pdf", "job_id": "3", "grade": "", "title": "", "company": "", "excerpt": ""},
    ])
    run = tmp_path / "run.csv"
    _write(run, [
        {"resume": "a.pdf", "rank": "2", "job_id": "2", "title": "", "company": ""},
        {"resume": "a.pdf", "rank": "1", "job_id": "1", "title": "", "company": ""},
        {"resume": "b.pdf", "rank": "1", "job_id": "3", "title": "", "company": ""},
    ])
    evaluate.score_retrieval(run)
    out = capsys.readouterr().out
    assert "Not scored" in out and "b.pdf" in out
    # a.pdf: ranks sorted to [2, 0] -> P@5 = 1/5, strict P@5 (grade 2) = 1/5, nDCG = 1.0 (ideal order)
    assert "a.pdf" in out and "0.20   0.20   1.000" in out


def test_excerpts_for_git_have_no_contact_details():
    text = "Apply to jobs@example.com or call (555) 010-0101. " + "Python " * 100
    out = evaluate._excerpt(text)
    assert "example.com" not in out and "010-0101" not in out
    assert out.endswith(" ...") and len(out.split()) <= evaluate.EXCERPT_WORDS + 6


def test_asking_sentence_picks_the_sentence_with_the_requirement():
    excerpt = "We are a fast-growing team. You have 3+ years with Kubernetes and Terraform. We offer lunch."
    assert evaluate._asking_sentence("Kubernetes experience", excerpt) == "You have 3+ years with Kubernetes and Terraform."


@pytest.mark.parametrize("names, expected", [
    (["a.pdf", "a.docx", "b.docx"], ["a.pdf", "b.docx"]),
])
def test_default_resumes_prefer_pdf(tmp_path, monkeypatch, names, expected):
    for name in names:
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(evaluate, "RESUME_DIR", tmp_path)
    assert [p.name for p in evaluate.default_resumes()] == expected
