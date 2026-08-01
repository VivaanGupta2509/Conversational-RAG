#!/usr/bin/env python3
"""
Run the full evaluation set through both pipelines, print a summary table,
and write results/eval_results.json + results/eval_report.md.

Usage:
    python run_eval.py
"""
import json
from pathlib import Path

from src.evaluate import render_markdown_report, run_evaluation

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    out = run_evaluation()

    print(f"Generator: {out['generator']}\n")
    print(f"{'metric':<18}{'basic':>10}{'improved':>12}")
    for metric in ("recall_at_k", "precision_at_k", "mrr", "keyword_coverage"):
        b = out["summary"]["basic"][metric]
        i = out["summary"]["improved"][metric]
        print(f"{metric:<18}{b:>10.3f}{i:>12.3f}")

    with open(RESULTS_DIR / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    report = render_markdown_report(out)
    with open(RESULTS_DIR / "eval_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\nWrote {RESULTS_DIR / 'eval_results.json'}")
    print(f"Wrote {RESULTS_DIR / 'eval_report.md'}")


if __name__ == "__main__":
    main()
