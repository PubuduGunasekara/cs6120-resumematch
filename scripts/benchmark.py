"""Times the pipeline on real resumes and compares three ways of calling the model.

Retrieval (validate and parse, typo correction, section split, embedding,
search and fusion, requirement excerpts) runs once per round; its result is
then given to every generation mode, so the modes differ only in how the
model is called:

  batched      one call that covers every retrieved posting (what the app does)
  per-posting  one call per posting, one after another
  parallel     the same calls as per-posting, sent at the same time

per-posting and parallel ask for at most ceil(max_items / postings) items per
call (2 for 8 items over 5 postings), so the total output budget matches
batched; --per-call-items overrides it. A call whose answer can't be used
(cut off, or not the expected JSON) is counted in "failed" and not retried,
so a mode's failure rate is visible instead of hidden in its time.

Needs the built index and a running Ollama. parallel is only faster than
per-posting if the Ollama server runs requests side by side
(OLLAMA_NUM_PARALLEL on the server).

Usage:
    python scripts/benchmark.py                                   # eval/resumes/*.docx, batched, 3 runs
    python scripts/benchmark.py RESUME.pdf ... --modes batched per-posting parallel --runs 3 --csv out.csv

The first round of each resume is a warm-up and is not counted (it loads
the embedding model and the LLM into memory). The order of the modes rotates
every round. Report the hardware line with any number you quote.
"""

import argparse
import csv
import json
import math
import os
import platform
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from dotenv import load_dotenv

from resumematch.generation.gap_analysis import build_prompt, parse_response, response_schema
from resumematch.generation.job_report import requirement_excerpt
from resumematch.generation.ollama_client import OllamaClient
from resumematch.ingest.validate import validate_resume
from resumematch.pipeline import load_config, resolve_persist_dir
from resumematch.preprocess.query_correction import correct_query
from resumematch.preprocess.resume_sections import split_resume
from resumematch.retrieval.embedder import Embedder
from resumematch.retrieval.fusion import fuse_rankings
from resumematch.retrieval.vector_store import VectorStore

RETRIEVAL_STAGES = ["validate+parse", "correct", "split", "embed", "search", "excerpts"]
MODES = ("batched", "per-posting", "parallel")
CSV_FIELDS = ["resume", "mode", "run", "calls", "failed", "claims", "kept", "prompt_chars",
              *RETRIEVAL_STAGES, "generate", "check", "total"]


def hardware() -> dict:
    cpu = platform.processor() or platform.machine()
    ram = None
    if platform.system() == "Darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        ram = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    elif Path("/proc/meminfo").exists():  # Linux, including inside Docker
        kb = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                  if line.startswith("MemTotal"))
        ram = kb / 2**20
        cpu = f"{cpu}, {os.cpu_count()} CPUs"
    gpu = None
    try:  # NVIDIA GPU, if any: "Tesla T4, 580.178.04, 15360 MiB"
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
        gpu = out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        gpu = None
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    try:
        ollama = requests.get(f"{host}/api/version", timeout=2).json().get("version")
    except requests.RequestException:
        ollama = None
    return {"cpu": cpu, "ram_gb": round(ram, 1) if ram else None, "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(), "gpu": gpu, "ollama": ollama, "ollama_host": host}


def retrieve(path: Path, cfg: dict, vocab: dict | None, embedder: Embedder,
             store: VectorStore) -> tuple[dict, str, list[dict]]:
    """The retrieval half of the pipeline, timed per stage: (times, resume text, excerpts)."""
    t = {}

    def timed(name, fn):
        start = time.perf_counter()
        out = fn()
        t[name] = time.perf_counter() - start
        return out

    text, _ = timed("validate+parse", lambda: validate_resume(path))
    query = timed("correct", lambda: correct_query(text, vocab, **cfg["query_correction"])[0] if vocab else text)
    sections = timed("split", lambda: split_resume(query, embedder.count_tokens, max_tokens=embedder.max_tokens - 32))
    vectors = timed("embed", lambda: embedder.embed([s.text for s in sections]))
    r = cfg["retrieval"]
    retrieved = timed("search", lambda: fuse_rankings(
        [(s.heading, store.query(v, top_k=r["per_section_k"])) for s, v in zip(sections, vectors, strict=False)],
        top_k=r["top_k"], max_per_company=r["max_per_company"]))
    excerpts = timed("excerpts", lambda: [requirement_excerpt(store.get_posting_chunks(p["job_id"]) or [p])[0]
                                          for p in retrieved])
    return t, text, excerpts


def _one_call(client: OllamaClient, text: str, excerpts: list[dict], cfg: dict, max_items: int) -> dict:
    """One model call over the given excerpts, then the claim checks on its answer."""
    gen, rep = cfg["generation"], cfg.get("report", {})
    prompt = build_prompt(text, excerpts, cover_each=rep.get("cover_each", False) and len(excerpts) > 1)
    schema = response_schema(len(excerpts), max_items=max_items)
    out = {"generate": 0.0, "check": 0.0, "claims": 0, "kept": 0, "failed": 0, "prompt_chars": len(prompt)}
    start = time.perf_counter()
    try:
        raw = client.generate(prompt, temperature=gen["temperature"],
                              max_tokens=rep.get("max_tokens", gen["max_tokens"]),
                              num_ctx=gen["num_ctx"], schema=schema)
    except ValueError:  # includes GenerationTruncatedError
        out["generate"], out["failed"] = time.perf_counter() - start, 1
        return out
    out["generate"] = time.perf_counter() - start
    start = time.perf_counter()
    try:
        result = parse_response(raw, excerpts, resume_text=text)
    except ValueError:
        out["check"], out["failed"] = time.perf_counter() - start, 1
        return out
    out["check"] = time.perf_counter() - start
    out["claims"] = len(result.matched) + len(result.missing) + len(result.unverified)
    out["kept"] = len(result.matched) + len(result.missing)
    return out


def generate(mode: str, client: OllamaClient, text: str, excerpts: list[dict], cfg: dict,
             per_call_items: int | None) -> dict:
    """Runs one generation mode. generate = wall-clock time of the model calls
    (for parallel, of all calls together); check = time spent in the claim checks."""
    max_items = cfg.get("report", {}).get("max_items", 8)
    if not excerpts:
        return {"calls": 0, "failed": 0, "claims": 0, "kept": 0, "prompt_chars": 0, "generate": 0.0, "check": 0.0}
    if mode == "batched":
        calls = [(excerpts, max_items)]
    else:
        items = per_call_items or max(1, math.ceil(max_items / len(excerpts)))
        calls = [([e], items) for e in excerpts]
    start = time.perf_counter()
    if mode == "parallel":
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            parts = list(pool.map(lambda call: _one_call(client, text, call[0], cfg, call[1]), calls))
    else:
        parts = [_one_call(client, text, ex, cfg, n) for ex, n in calls]
    wall = time.perf_counter() - start
    check = sum(p["check"] for p in parts)
    return {"calls": len(calls), "failed": sum(p["failed"] for p in parts),
            "claims": sum(p["claims"] for p in parts), "kept": sum(p["kept"] for p in parts),
            "prompt_chars": sum(p["prompt_chars"] for p in parts),
            "generate": wall - check if mode != "parallel" else wall, "check": check}


def _median(rows: list[dict], key: str) -> float:
    return statistics.median(r[key] for r in rows)


def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("resumes", nargs="*", type=Path)
    parser.add_argument("--runs", type=int, default=3, help="timed rounds per resume, after one warm-up")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["batched"], help="generation modes to compare")
    parser.add_argument("--per-call-items", type=int, help="items per call for per-posting and parallel")
    parser.add_argument("--csv", type=Path, help="write one row per resume, mode and run here")
    parser.add_argument("--json", type=Path, help="also write the hardware line and every row here")
    args = parser.parse_args()
    paths = args.resumes or sorted(Path("eval/resumes").glob("*.docx"))

    cfg = load_config()
    vocab_path = Path("data/processed/domain_vocab.json")
    vocab = json.loads(vocab_path.read_text()) if vocab_path.exists() else None
    embedder = Embedder(os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    store = VectorStore(persist_dir=resolve_persist_dir(cfg))
    client = OllamaClient()
    hw = hardware()
    print(f"Hardware: {hw['cpu']}, {hw['ram_gb']} GB RAM, GPU {hw['gpu'] or 'none detected'}, {hw['os']}, "
          f"Python {hw['python']}, Ollama {hw['ollama']} at {hw['ollama_host']}, model {client.model}")
    print(f"Index: {store.count():,} chunks. Modes: {', '.join(args.modes)}. "
          f"Rounds per resume: {args.runs} (after 1 warm-up). Times in seconds.\n")

    rows: list[dict] = []
    for path in paths:
        _t, text, excerpts = retrieve(path, cfg, vocab, embedder, store)  # warm-up
        generate(args.modes[0], client, text, excerpts, cfg, args.per_call_items)
        for run in range(1, args.runs + 1):
            times, text, excerpts = retrieve(path, cfg, vocab, embedder, store)
            shift = (run - 1) % len(args.modes)
            for mode in args.modes[shift:] + args.modes[:shift]:   # rotate so no mode always goes first
                g = generate(mode, client, text, excerpts, cfg, args.per_call_items)
                total = sum(times.values()) + g["generate"] + g["check"]
                rows.append({"resume": path.name, "mode": mode, "run": run, **g, **times, "total": total})
            print(f"{path.name}: round {run} of {args.runs} done")

    print(f"\n{'resume':<42}{'mode':>12}{'generate':>10}{'total':>9}{'calls':>7}{'claims':>8}{'kept':>6}{'failed':>8}")
    for path in paths:
        for mode in args.modes:
            sub = [r for r in rows if r["resume"] == path.name and r["mode"] == mode]
            print(f"{path.name:<42}{mode:>12}{_median(sub, 'generate'):>10.2f}{_median(sub, 'total'):>9.2f}"
                  f"{sub[0]['calls']:>7}{_median(sub, 'claims'):>8.1f}{_median(sub, 'kept'):>6.1f}"
                  f"{sum(r['failed'] for r in sub):>8}")

    print("\nOver all resumes and rounds (medians; failed is a total):")
    for mode in args.modes:
        sub = [r for r in rows if r["mode"] == mode]
        totals = [r["total"] for r in sub]
        print(f"  {mode:<12} total {statistics.median(totals):.1f} s (min {min(totals):.1f}, max {max(totals):.1f}), "
              f"generate {_median(sub, 'generate'):.1f} s, claims {_median(sub, 'claims'):.1f}, "
              f"kept {_median(sub, 'kept'):.1f}, failed {sum(r['failed'] for r in sub)} of "
              f"{sum(r['calls'] for r in sub)} calls, n = {len(sub)}")
    retrieval = {s: statistics.median(r[s] for r in rows) for s in RETRIEVAL_STAGES}
    print("  retrieval stages (shared by every mode): "
          + ", ".join(f"{s} {v:.3f}" for s, v in retrieval.items()))

    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: f"{r[k]:.3f}" if isinstance(r[k], float) else r[k] for k in CSV_FIELDS})
        print(f"\nWrote {len(rows)} rows to {args.csv}")
    if args.json:
        args.json.write_text(json.dumps({"hardware": hw, "model": client.model, "modes": args.modes,
                                         "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
