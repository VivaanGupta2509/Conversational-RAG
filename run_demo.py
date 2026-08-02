#!/usr/bin/env python3
"""
Run a few multi-turn demo conversations through all three pipeline modes
(basic / rewrite / extended) and print a side-by-side comparison.

Usage:
    python run_demo.py                # run built-in demo conversations
    python run_demo.py --interactive  # chat interactively (extended mode)
"""
import argparse

from src.corpus import load_corpus
from src.pipeline import VALID_MODES, ConversationalRAG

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


def print_turn(mode: str, out: dict):
    print(f"  [{mode}]")
    if out["rewritten_query"] != out["query"]:
        print(f"    rewritten query -> {out['rewritten_query']}")
    ids = ", ".join(f"{r['doc_id']}({r['score']:.2f})" for r in out["retrieved"])
    print(f"    retrieved: {ids}")
    print(f"    answer: {out['answer']}")


def run_demo():
    docs = load_corpus()
    print(f"Generator: {ConversationalRAG(docs=docs, mode='basic').generator.name}")
    print(f"Rewriter (rewrite/extended modes): {ConversationalRAG(docs=docs, mode='rewrite').rewriter.name}")
    print(f"Modes compared: {', '.join(VALID_MODES)}")
    print("=" * 90)

    for i, conv in enumerate(DEMO_CONVERSATIONS, start=1):
        print(f"\nCONVERSATION {i}")
        print("-" * 90)
        pipelines = {mode: ConversationalRAG(docs=docs, mode=mode) for mode in VALID_MODES}
        for turn_num, query in enumerate(conv, start=1):
            print(f"\nTurn {turn_num} — User: {query}")
            for mode in VALID_MODES:
                out = pipelines[mode].ask(query)
                print_turn(mode, out)
        print()


def run_interactive():
    docs = load_corpus()
    pipeline = ConversationalRAG(docs=docs, mode="extended")
    print("Interactive mode (extended pipeline: rewrite + hybrid + rerank).")
    print("Type 'quit' to exit, 'reset' to clear history.\n")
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
