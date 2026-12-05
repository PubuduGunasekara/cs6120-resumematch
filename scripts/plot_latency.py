"""Plots and summarizes benchmark CSVs written by scripts/benchmark.py --csv.

Each argument is CSV:LABEL, the label naming the hardware or server setting:

    python scripts/plot_latency.py eval/runs/latency-m4.csv:"Apple M4" \\
        eval/runs/latency-t4.csv:"T4 (default)" --out docs/figures

Writes two figures and prints a summary table:
  latency_by_mode.png      median total time per resume, per mode and label
  latency_vs_claims.png    generation time against claims proposed, every run

Needs matplotlib (pip install matplotlib); nothing else in the app uses it.
"""

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODES = ["batched", "per-posting", "parallel"]
MARKERS = ["o", "s", "^", "D"]


def load(spec: str) -> tuple[str, list[dict]]:
    path, _, label = spec.partition(":")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key in ("total", "generate"):
            r[key] = float(r[key])
        for key in ("claims", "kept", "calls", "failed"):
            r[key] = int(r[key])
    return label or Path(path).stem, rows


def summary(runs: list[tuple[str, list[dict]]]) -> None:
    print(f"{'label':<16}{'mode':<13}{'median total s':>15}{'IQR s':>14}{'kept':>7}{'kept/s':>8}"
          f"{'failed':>8}{'n':>5}")
    for label, rows in runs:
        for mode in MODES:
            sub = [r for r in rows if r["mode"] == mode]
            if not sub:
                continue
            totals = sorted(r["total"] for r in sub)
            q = statistics.quantiles(totals, n=4) if len(totals) > 1 else [totals[0]] * 3
            kept = statistics.median(r["kept"] for r in sub)
            rate = statistics.median(r["kept"] / r["total"] for r in sub)
            print(f"{label:<16}{mode:<13}{statistics.median(totals):>15.1f}"
                  f"{f'{q[0]:.1f} to {q[2]:.1f}':>14}{kept:>7.1f}{rate:>8.2f}"
                  f"{sum(r['failed'] for r in sub):>8}{len(sub):>5}")


def plot_by_mode(runs: list[tuple[str, list[dict]]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(runs)
    for i, (label, rows) in enumerate(runs):
        offset = (i - (len(runs) - 1) / 2) * width
        present = [(j, m) for j, m in enumerate(MODES) if any(r["mode"] == m for r in rows)]
        medians = [statistics.median(r["total"] for r in rows if r["mode"] == m) for _, m in present]
        bars = ax.bar([j + offset for j, _ in present], medians, width, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
        # A mode this run didn't include gets no bar, and a note instead of a misleading 0.
        for j, m in enumerate(MODES):
            if all(m != pm for _, pm in present):
                ax.text(j + offset, 0.3, "not run", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)   # headroom so the legend never covers a bar label
    ax.set_xticks(range(len(MODES)), MODES)
    plt.xlabel("Generation mode")
    plt.ylabel("Median total time per resume (s)")
    ax.set_title("ResumeMatch latency by mode (llama3.2:3b, 5 resumes x 3 rounds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "latency_by_mode.png", dpi=150)
    plt.close(fig)


def plot_vs_claims(runs: list[tuple[str, list[dict]]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (label, rows) in enumerate(runs):
        for mode in MODES:
            sub = [r for r in rows if r["mode"] == mode]
            if sub:
                ax.scatter([r["claims"] for r in sub], [r["generate"] for r in sub],
                           marker=MARKERS[i % len(MARKERS)], alpha=0.7, label=f"{label}, {mode}")
    plt.xlabel("Claims proposed by the model (requirements checked)")
    plt.ylabel("Generation time (s)")
    ax.set_title("Generation time against number of claims, every run")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "latency_vs_claims.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csvs", nargs="+", help="CSV:LABEL pairs from benchmark.py --csv")
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = [load(spec) for spec in args.csvs]
    summary(runs)
    plot_by_mode(runs, args.out)
    plot_vs_claims(runs, args.out)
    print(f"\nWrote {args.out / 'latency_by_mode.png'} and {args.out / 'latency_vs_claims.png'}")


if __name__ == "__main__":
    main()
