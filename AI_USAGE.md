# AI Usage Note

This project was built with Claude (Anthropic) as a pair-programmer inside an
agentic coding environment (Claude with file/bash tool access). This note is
an honest account of what the AI did, where it worked well, where it didn't,
and what I (the human reviewing/directing it) changed or would change. It
covers both the original build and a subsequent restructuring.

## Where AI helped

- **Scaffolding speed.** Generating the initial module layout and boilerplate
  (argparse CLIs, pytest fixtures, `.gitignore`) was fast and mostly correct
  on the first pass.
- **Writing the synthetic corpus.** Drafting 16 internally-consistent
  fictional documents (with facts like "Enterprise" that stay consistent
  across pricing, SLA, compliance, and backup docs) is tedious by hand; the
  model did it quickly and coherently.
- **Generating the eval conversations.** Drafting realistic ambiguous
  follow-up questions ("What about that tier?", "How often do I need to
  rotate it?") was good raw material.
- **The refactor into a 3-way ablation.** When asked to stop bundling query
  rewriting + hybrid retrieval + reranking into one "improved" mode, the
  model correctly identified the core invariant needed to make the
  comparison valid: `basic` and `rewrite` must use the *literal same
  retriever instance type*, and `rewrite`/`extended` must rewrite queries
  *identically*, so that each pairwise delta isolates exactly one variable.
  It also encoded these invariants as explicit tests
  (`test_basic_and_rewrite_modes_use_the_same_underlying_retriever_class`,
  `test_extended_mode_also_rewrites_queries`) rather than just asserting it
  in a docstring — that was a good instinct I kept as-is.
- **Recognizing the corpus was too small for a fair "embeddings" claim.**
  Given the sandbox has no network access to huggingface.co, the model
  proposed an offline LSA (TF-IDF + TruncatedSVD) fallback instead of either
  skipping "embeddings" entirely or silently mislabeling TF-IDF as an
  embedding. It also wrote the opt-in path for real `sentence-transformers`
  embeddings so the design isn't permanently limited by this sandbox's
  constraints.

## Where AI fell short / needed correction

- **Overclaiming results (recurring issue, both versions).** In the first
  version, a draft README implied the bundled "improved" pipeline strictly
  beat "basic" on every metric before I'd actually run the eval. In this
  version, after the refactor, I again ran `run_eval.py` myself before
  writing any results section — and the real numbers showed something the
  model would not have surfaced on its own if I hadn't asked for the
  isolated per-turn detail: `extended` mode (hybrid BM25+embeddings+rerank)
  actually *underperforms* `rewrite` alone on Recall@3, Precision@3, and MRR.
  I made sure the README states this plainly as the headline finding of the
  ablation, rather than downplaying it or leading with the one metric
  (keyword coverage) where `extended` does win.
- **The initial explanation for the `extended` regression was speculative
  and I flagged it as such.** The model's proposed explanation — that LSA
  needs more data than a 16-doc corpus provides, and a real trained
  embedding model would likely behave differently — is plausible given how
  LSA works, but neither I nor the model could verify it in this sandbox
  (no internet access to download a real embedding model to test the
  counterfactual). I explicitly wrote this into the README as an
  unconfirmed hypothesis rather than letting it read as a settled
  explanation, and pointed to the `RAG_USE_ST_EMBEDDINGS=1` opt-in as the
  way someone with full internet access could actually test it.
- **The "rerank" and "rewrite" components are heuristics, not models.** Left
  unchecked, descriptions of these can imply more sophistication than a
  token-overlap heuristic or a pronoun-cue list actually has. I kept the
  README and docstrings explicit that these are lightweight, deliberate
  stand-ins, not learned rerankers or trained coreference resolvers.
- **Silent failure modes in generated code.** An early version of the
  extractive generator didn't handle the case where zero sentences overlap
  the query — it returned an empty string. I asked for and verified an
  explicit fallback (first sentence, not nothing).
- **Test assertions initially targeted round numbers instead of measured
  behavior.** I ran the code first, inspected actual scores/vectors, then
  wrote assertions against verified, reproducible behavior (e.g., "all
  scores near zero" or "cosine similarity to the correct doc is higher than
  to an unrelated one", rather than a brittle exact decimal).

## What I changed myself

- Directed the overall restructuring decision: three explicit modes instead
  of two, with the retriever held constant across one comparison and the
  rewriter held constant across the other — this was a specific ask, not
  something the model proposed unprompted.
- Rewrote the "Results" section of the README from the actual
  `run_eval.py` output and the per-turn JSON, including tracing the
  conv4/turn2 regression by hand (`rewrite` ranks `d12` at position 2;
  `extended` drops it out of the top 3 entirely) to explain *why* the
  extended mode regressed, rather than reporting the aggregate delta
  without investigating it.
- Deliberately kept conv5 (the "notified before it gets there" → billing
  alerts turn) in the eval set, which fails under every configuration
  tested, specifically so the eval set isn't curated to only show wins.
- Verified every number and retrieved-doc-ID list quoted in the README
  against an actual run of `run_eval.py` / `run_demo.py` in this repo.

## Net assessment

AI assistance was a strong accelerant for scaffolding, corpus writing, and
correctly identifying the invariants needed for a valid ablation. My ongoing
responsibility was verifying claims against actual execution — especially
resisting the pull to report only the metric that made the extension look
good, and instead reporting (and trying to explain) the metrics where it
didn't.
