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
    modes = list(out["summary"].keys())

    print(f"Generator: {out['generator']}\n")
    header = f"{'metric':<18}" + "".join(f"{m:>12}" for m in modes)
    print(header)
    for metric in ("recall_at_k", "precision_at_k", "mrr", "keyword_coverage"):
        row = f"{metric:<18}" + "".join(f"{out['summary'][m][metric]:>12.3f}" for m in modes)
        print(row)

    print("\nIsolated deltas:")
    for label, delta in out["deltas"].items():
        print(f"  {label}")
        for metric, value in delta.items():
            sign = "+" if value >= 0 else ""
            print(f"    {metric}: {sign}{value:.3f}")

    with open(RESULTS_DIR / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    report = render_markdown_report(out)
    with open(RESULTS_DIR / "eval_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\nWrote {RESULTS_DIR / 'eval_results.json'}")
    print(f"Wrote {RESULTS_DIR / 'eval_report.md'}")


if __name__ == "__main__":
    main()
