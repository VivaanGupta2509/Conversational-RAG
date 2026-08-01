# AI Usage Note

This project was built with Claude (Anthropic) as a pair-programmer inside an
agentic coding environment (Claude with file/bash tool access). This note is
an honest account of what the AI did, where it worked well, where it didn't,
and what I (the human reviewing/directing it) changed or would change.

## Where AI helped

- **Scaffolding speed.** Generating the initial module layout
  (`corpus.py`/`retrieval.py`/`rewriter.py`/`generator.py`/`pipeline.py`/
  `evaluate.py`) and boilerplate (argparse CLIs, pytest fixtures, `.gitignore`)
  was fast and mostly correct on the first pass — this is exactly the kind of
  repetitive, well-specified work LLMs are good at.
- **Writing the synthetic corpus.** Drafting 16 internally-consistent,
  cross-referencing fictional documents (with numbers that stay consistent
  across docs — e.g., "Enterprise" appearing consistently in pricing, SLA,
  compliance, and backup docs) is tedious to do by hand and the model did it
  quickly and coherently.
- **Generating the eval conversations.** Drafting realistic ambiguous
  follow-up questions ("What about that tier?", "How often do I need to
  rotate it?") that plausibly occur in real conversational usage was
  something the model produced good raw material for.
- **Docstring-driven design rationale.** The model was good at writing out
  *why* a component works the way it does (e.g., the hybrid-retrieval and
  rerank docstrings in `retrieval.py`) in a way that doubles as documentation.

## Where AI fell short / needed correction

- **Overclaiming results.** The model's first instinct in a draft README was
  to write an evaluation summary implying the improved pipeline strictly beat
  the basic one on every metric. When I actually ran `run_eval.py` and looked
  at the numbers, Recall@3 and Precision@3 came out **tied**, and there's a
  genuine regression on one conversation (conv4/turn2). I rewrote the results
  section to report the real numbers, including the tie and the regression,
  instead of a story that would have been more flattering but untrue. This is
  the single most important correction I made — an eval report that only
  shows wins isn't a real eval report.
- **The "rerank" and "rewrite" components are heuristics, not models.**
  Left unchecked, it's easy for a description of these components to imply
  more sophistication than a token-overlap heuristic or a pronoun-cue list
  actually has. I made sure the README and docstrings are explicit that these
  are lightweight stand-ins (chosen deliberately to keep the prototype
  dependency-free and API-key-free), not learned rerankers or trained
  coreference resolvers, and pointed to exactly where a real model would slot
  in.
- **Silent failure modes in generated code.** An early version of the
  extractive generator didn't handle the case where zero sentences overlap
  the query at all (e.g., a doc genuinely irrelevant to the query) — it would
  return an empty answer string. I asked for and verified a fallback (return
  the first sentence rather than nothing) and added it as an explicit
  behavior, not just a default that happened to work in the demo cases I
  tried by hand.
- **Test cases initially asserted round numbers instead of measured
  behavior.** A first draft of `tests/test_retrieval.py` asserted a specific
  similarity score threshold that I hadn't actually verified against the real
  vectorizer output. I ran the code first, inspected actual scores, and then
  rewrote the assertions to match verified, reproducible behavior (e.g. "all
  scores near zero" rather than a specific decimal that would be brittle to
  tokenizer changes).

## What I changed myself

- Rewrote the "Honest reading of these numbers" section of the README from
  scratch after running `run_eval.py` myself and reading the per-turn JSON —
  this is not something I let the model summarize unchecked.
- Deliberately kept one eval conversation (conv5) where I could tell in
  advance, from reading the docs, that lexical retrieval would likely fail
  even after rewriting ("notified before it gets there" → billing alerts),
  specifically so the eval set wouldn't be selected to only show wins.
- Decided the scope tradeoff explicitly documented in the README's "Why this
  design" section: bundling all three techniques (rewriting + hybrid +
  rerank) rather than isolating one, because in practice they solve different
  problems in the pipeline — a decision I made based on how conversational
  RAG systems are typically built, not something the model chose unprompted.
- Verified every number quoted in the README against an actual run of
  `run_eval.py` / `run_demo.py` in this repo, rather than trusting
  generated example output.

## Net assessment

For a scaffolding-and-first-draft task like this, AI assistance was a strong
accelerant — probably 3-4x faster than writing all the modules, tests, and
docs from scratch. The main ongoing responsibility on my end was **verifying
claims against actual execution** (especially eval numbers) and making sure
the documentation didn't overstate what simple heuristic components actually
do.
