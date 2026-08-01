#!/usr/bin/env python3
"""
Run a few multi-turn demo conversations through both the basic and improved
pipelines and print a side-by-side comparison.

Usage:
    python run_demo.py                # run built-in demo conversations
    python run_demo.py --interactive  # chat interactively (improved mode)
"""
import argparse
import sys

from src.corpus import load_corpus
from src.pipeline import ConversationalRAG

DEMO_CONVERSATIONS = [
    [
        "How does authentication work for the API?",
        "How often do I need to rotate it?",
        "Is there a rate limit I should know about?",
    ],
    [
        "What's the uptime guarantee?",
        "What happens if you don't meet it?",
        "Can I get support during one of those?",
    ],
    [
        "What are the pricing tiers for NimbusStack?",
        "Does the Enterprise tier include HIPAA compliance?",
        "What about data retention for that tier?",
    ],
]


def print_turn(mode_label: str, out: dict, show_rewrite: bool):
    print(f"  [{mode_label}]")
    if show_rewrite and out["rewritten_query"] != out["query"]:
        print(f"    rewritten query -> {out['rewritten_query']}")
    ids = ", ".join(f"{r['doc_id']}({r['score']:.2f})" for r in out["retrieved"])
    print(f"    retrieved: {ids}")
    print(f"    answer: {out['answer']}")


def run_demo():
    docs = load_corpus()
    print(f"Generator: {ConversationalRAG(docs=docs, mode='basic').generator.name}")
    print(f"Rewriter (improved mode): {ConversationalRAG(docs=docs, mode='improved').rewriter.name}")
    print("=" * 90)

    for i, conv in enumerate(DEMO_CONVERSATIONS, start=1):
        print(f"\nCONVERSATION {i}")
        print("-" * 90)
        basic = ConversationalRAG(docs=docs, mode="basic")
        improved = ConversationalRAG(docs=docs, mode="improved")
        for turn_num, query in enumerate(conv, start=1):
            print(f"\nTurn {turn_num} — User: {query}")
            b_out = basic.ask(query)
            i_out = improved.ask(query)
            print_turn("basic", b_out, show_rewrite=False)
            print_turn("improved", i_out, show_rewrite=True)
        print()


def run_interactive():
    docs = load_corpus()
    pipeline = ConversationalRAG(docs=docs, mode="improved")
    print("Interactive mode (improved pipeline). Type 'quit' to exit, 'reset' to clear history.\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            continue
        if query.lower() in {"quit", "exit"}:
            break
        if query.lower() == "reset":
            pipeline.reset()
            print("(history cleared)\n")
            continue
        out = pipeline.ask(query)
        if out["rewritten_query"] != out["query"]:
            print(f"  (rewritten -> {out['rewritten_query']})")
        print(f"Assistant: {out['answer']}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    if args.interactive:
        run_interactive()
    else:
        run_demo()
