# Conversational RAG Prototype: An Ablation of Query Rewriting, Hybrid Retrieval, and Reranking

A small, fully self-contained conversational RAG (retrieval-augmented generation)
prototype over a synthetic document set, structured as a **clean 3-way ablation**
so each technique's contribution can be measured in isolation, rather than one
bundled "improved" pipeline where you can't tell which change caused a result.

```
basic:     Query → TF-IDF → Answer
rewrite:   Query → Rewrite → TF-IDF → Answer          (isolates: does query rewriting help?)
extended:  Query → Rewrite → Hybrid(BM25+embeddings) [→ Rerank] → Answer   (optional extension)
```

`basic` and `rewrite` use the **exact same retriever** (TF-IDF cosine
similarity) — the only difference is whether the query was rewritten against
conversation history first. That makes `rewrite − basic` a clean measurement
of query rewriting's effect, with nothing else confounding it.

`rewrite` and `extended` both rewrite the query the same way — the only
difference is the retriever (`extended` swaps in hybrid BM25+embeddings
retrieval, with an optional reranking stage). That makes `extended − rewrite`
a clean measurement of the hybrid+rerank retriever's effect, independent of
rewriting.

It runs entirely offline with zero API keys by default (a mock/fallback
mode), and can optionally use Claude for query rewriting/generation, and real
neural embeddings, if configured. See [Optional: LLM & real embeddings](#optional-llm--real-embeddings).

---

## TL;DR — run it

```bash
pip install -r requirements.txt

python run_demo.py          # multi-turn demo, all 3 modes side-by-side
python run_eval.py          # full evaluation + isolated deltas, writes results/
python -m pytest tests/ -v  # unit + integration tests (29 tests)
```

No API key is required for any of the above.

**Interactive chat**, if you want to ask your own questions rather than the
built-in demo conversations:

```bash
python run_demo.py --interactive                    # chat with "extended" (default)
python run_demo.py --interactive --mode basic        # chat with basic only
python run_demo.py --interactive --mode rewrite       # chat with rewrite only
python run_demo.py --interactive --compare            # every message answered by all 3 at once
```

`--compare` is the most useful for seeing the effect directly: ask a
standalone question, then a deliberately ambiguous follow-up ("how often do
I need to rotate it?"), and watch how `basic` and `rewrite` diverge.

---

## Why a 3-way ablation instead of one "improved" pipeline

The original version of this prototype bundled query rewriting + hybrid
retrieval + reranking into a single "improved" mode compared against "basic".
That made for a nice demo but a bad experiment: if the improved pipeline
scored higher, there was no way to know *which* of the three changes was
responsible, or whether one change was actually hurting while another
carried it.

The fix is to hold the retriever constant while testing rewriting
(`basic` vs `rewrite`), and hold rewriting constant while testing the
retriever (`rewrite` vs `extended`). Each comparison then isolates exactly
one variable. This is standard ablation-study methodology, and it changed
the actual conclusions — see [Results](#results-this-run) below, where the
extended retriever turns out to slightly *underperform* rewriting alone on
this corpus, which the old bundled comparison would have hidden.

---

## Architecture
```## Architecture

```text
                         ┌──────────────────────────────┐
                         │       ConversationalRAG      │
                         │        src/pipeline.py       │
                         │                              │
                         │  basic │ rewrite │ extended  │
                         │     In-memory history        │
                         └──────────────┬───────────────┘
                                        │
                                  User Query
                                        │
                                        ▼
                ┌───────────────────────────────────────────────┐
                │              1. QUERY REWRITING               │
                │                 src/rewriter.py               │
                │                                               │
                │  BASIC ────────────────► Skip                 │
                │                                               │
                │  REWRITE / EXTENDED ───► RuleBased / LLM      │
                │                          Rewriter             │
                │                                               │
                │  Converts follow-up queries into standalone   │
                │  queries using conversation history.          │
                └──────────────────────────┬────────────────────┘
                                           │
                              Standalone / Rewritten Query
                                           │
                                           ▼
        ┌─────────────────────────────────────────────────────────────────┐
        │                       2. DOCUMENT RETRIEVAL                     │
        │                          src/retrieval.py                       │
        │                                                                 │
        │   ┌──────────────────────┐       ┌──────────────────────────┐   │
        │   │ BASIC / REWRITE      │       │ EXTENDED                 │   │
        │   │                      │       │                          │   │
        │   │ BasicRetriever       │       │ HybridRetriever          │   │
        │   │                      │       │                          │   │
        │   │ TF-IDF               │       │ BM25 + Embeddings        │   │
        │   │ +                    │       │       ↓                  │   │
        │   │ Cosine Similarity    │       │ Score Fusion             │   │
        │   │                      │       │       ↓                  │   │
        │   │ → Top-k Documents    │       │ Optional Reranking       │   │
        │   └──────────────────────┘       │       ↓                  │   │
        │                                  │ → Top-k Documents        │   │
        │                                  └──────────────────────────┘   │
        └──────────────────────────────────────┬──────────────────────────┘
                                               │
                                      Relevant Documents
                                               │
                                               ▼
                ┌───────────────────────────────────────────────┐
                │                3. ANSWER GENERATION           │
                │                  src/generator.py             │
                │                                               │
                │       ┌────────────────────────────────┐      │
                │       │      SAME ACROSS ALL MODES     │      │
                │       └────────────────────────────────┘      │
                │                                               │
                │   ExtractiveGenerator  → Sentence extraction  │
                │   LLMGenerator         → Claude (optional)    │
                │                                               │
                │                    ↓                          │
                │               Final Answer                    │
                └──────────────────────────┬────────────────────┘
                                           │
                                           ▼
                         ┌──────────────────────────────┐
                         │       4. CONVERSATION        │
                         │            MEMORY            │
                         │                              │
                         │  query + rewrite + retrieved │
                         │  docs + answer               │
                         │            ↓                 │
                         │      self.history            │
                         │            ↓                 │
                         │       Next Query             │
                         └──────────────────────────────┘

| Component | Description |
|---|---|
| **`src/corpus.py`** | Loads the synthetic document corpus from `data/corpus.json`. |
| **`src/rewriter.py`** | Handles rule-based or Claude-based query rewriting for conversational follow-ups. |
| **`src/retrieval.py`** | Implements TF-IDF retrieval and the extended BM25 + embedding hybrid retriever. |
| **`src/embeddings.py`** | Provides offline SVD-based embeddings or optional SentenceTransformer embeddings. |
| **`src/generator.py`** | Provides extractive generation or optional Claude-based grounded generation. |
| **`src/pipeline.py`** | Orchestrates rewriting, retrieval, generation, and conversation history. |
| **`src/evaluate.py`** | Calculates Recall@k, Precision@k, MRR, and answer-quality metrics across all modes. |
| **`run_demo.py`** | Runs the scripted comparison or interactive demo. |
| **`run_eval.py`** | Runs evaluation and writes results to `results/`. |

 BASIC
 Query ──────────► TF-IDF ──────────► Generate
                    │
                  Top-k


 REWRITE
 Query ──► Rewrite ──► TF-IDF ──────► Generate
             ▲
             │
          History


 EXTENDED
 Query ──► Rewrite ──► BM25 + Embeddings
             ▲                 │
             │              Rerank
          History              │
                               ▼
                            Generate
```


## Document set

`data/corpus.json` — 16 short synthetic documents describing a fictional
cloud platform, **NimbusStack** (pricing, security, API auth, regions, SLA,
support, data retention, compliance, networking, autoscaling, billing,
backups, onboarding, integrations, rate limits, incident response).
Synthetic and fictional on purpose — license-clean, reproducible, and small
enough that every retrieval decision can be traced by hand.

---

## Results (this run)

Run via `python run_eval.py` (extractive generator, offline LSA embeddings —
the default zero-API-key configuration). Full detail in
[`results/eval_report.md`](results/eval_report.md) /
[`results/eval_results.json`](results/eval_results.json).

| Metric | basic | rewrite | extended |
|---|---|---|---|
| Recall@3 | 0.846 | **0.923** | 0.846 |
| Precision@3 | 0.308 | **0.333** | 0.308 |
| MRR | 0.795 | **0.846** | 0.808 |
| Keyword coverage | 0.590 | 0.692 | **0.718** |

### Isolated delta 1 — `rewrite − basic` (effect of query rewriting alone)

| Metric | Δ |
|---|---|
| Recall@3 | **+0.077** |
| Precision@3 | +0.026 |
| MRR | +0.051 |
| Keyword coverage | +0.103 |

**Query rewriting helps, clearly and consistently, on every metric.** With
the retriever held constant (both use plain TF-IDF), the only change is
whether ambiguous follow-ups get contextualized against history first. The
clearest single example: *"How often do I need to rotate it?"* — with no
rewriting, all three top TF-IDF candidates score exactly 0.00 (zero shared
vocabulary) and the pipeline confabulates an unrelated answer about pricing
tiers. With rewriting, the query becomes *"...(regarding: authentication
work api)"* and TF-IDF correctly finds the API-authentication doc at
score 0.53.

### Isolated delta 2 — `extended − rewrite` (effect of hybrid BM25+embeddings [+rerank] alone)

| Metric | Δ |
|---|---|
| Recall@3 | **−0.077** |
| Precision@3 | −0.026 |
| MRR | −0.038 |
| Keyword coverage | +0.026 |

**This is the honest, non-obvious finding of this project: on this corpus,
adding hybrid retrieval + reranking on top of rewriting made retrieval
*slightly worse*, not better**, despite each individual technique sounding
like a strict improvement on paper. Digging into the per-turn detail
(`results/eval_report.md`) shows exactly why: on conv4/turn2 ("Does that
also apply to backups?"), `rewrite` mode correctly ranks the backup-policy
doc (`d12`) at position 2, but `extended` mode drops it out of the top 3
entirely — the LSA-embedding similarity score for that query spreads
attention across several tangentially-related docs (regions, networking)
in a way that dilutes the strong, precise BM25 signal for "backups". Score
margins are also visibly worse-behaved: `extended` mode's top-3 scores are
often closer together than `rewrite` mode's TF-IDF scores, meaning it's less
confident even when it's right.

The likely root cause is **corpus size**: LSA/TruncatedSVD needs enough
documents and vocabulary overlap to learn a meaningful latent semantic
space, and 16 documents is not much data for that. A real trained embedding
model (`sentence-transformers`, opt-in via `RAG_USE_ST_EMBEDDINGS=1` — see
below) would likely behave differently, since it doesn't need to learn
structure from this corpus at all; it comes pre-trained on a much larger
distribution. I did not have network access to verify this in the sandbox
this was built in (see [Limitations](#assumptions--limitations)), so this is
a plausible explanation, not a confirmed one — it's exactly the kind of
follow-up experiment this ablation structure makes easy to run and report
honestly instead of guessing.

Keyword coverage is the one metric where `extended` wins even in retrieval-degraded
cases — likely because the extractive generator sometimes still surfaces a
usable secondary sentence from a nearby-but-wrong-rank document.

**Practical takeaway:** on a small corpus, query rewriting is doing almost
all of the useful work here, and hybrid+rerank adds complexity without a
clear payoff. That's a genuinely useful thing to learn from an ablation —
and it's exactly the kind of conclusion the previous, bundled "improved"
pipeline could not have surfaced.

### Structured validation checklist

`tests/` (29 tests) encodes these as pass/fail assertions:

- [x] `BasicRetriever` finds the right doc for an unambiguous standalone query
- [x] `BasicRetriever` demonstrably fails (near-zero score) on a bare
      pronoun-only follow-up with no context
- [x] `basic` and `rewrite` modes use the exact same retriever class
      (the invariant that makes their comparison valid)
- [x] `rewrite` mode recovers a follow-up that `basic` mode gets wrong
- [x] `extended` mode uses a *different* retriever class than `rewrite`
      (the invariant that makes *that* comparison valid)
- [x] `extended` mode rewrites queries the same way `rewrite` does
- [x] `HybridRetriever` finds the obvious match on a standalone query
- [x] `HybridRetriever` can run with reranking disabled (isolates hybrid
      retrieval from reranking)
- [x] `LocalSVDEmbedder` produces vectors for every doc, at consistent
      dimensionality with query vectors
- [x] LSA embedding space places a pricing query closer to the pricing doc
      than to an unrelated doc (sanity check that it's doing *something*
      reasonable)
- [x] `get_embedder()` defaults to the offline backend without explicit opt-in
- [x] Rule-based rewriter is a no-op on standalone queries / with no history
- [x] Rule-based rewriter injects prior-turn context on an ambiguous follow-up
- [x] Conversation history accumulates correctly; `reset()` clears it
- [x] Invalid `mode` raises `ValueError`
- [x] `run_evaluation()` produces a summary for all three modes and both
      isolated deltas without raising
- [x] `run_evaluation()` supports running a subset of modes (e.g.
      basic+rewrite only, skipping the more expensive extended pipeline)

Run with: `python -m pytest tests/ -v`.

---

## Sample multi-turn run (from `python run_demo.py`)

```
Turn 2 — User: How often do I need to rotate it?
  [basic]
    retrieved: d1(0.00), d2(0.00), d3(0.00)
    answer: Starter is free for up to 2 projects and 1 team member.        <-- WRONG
  [rewrite]
    rewritten query -> "How often do I need to rotate it? (regarding:
                         authentication work api)"
    retrieved: d3(0.53), d15(0.18), d14(0.08)
    answer: ...should be rotated every 90 days for security.                <-- CORRECT
  [extended]
    rewritten query -> (same rewrite)
    retrieved: d3(0.58), d15(0.21), d9(0.20)
    answer: ...should be rotated every 90 days for security.                <-- CORRECT
```

Full three-way output for all demo conversations is reproducible any time
with `python run_demo.py`.

---

## Evaluation methodology

`data/eval_set.json` — 5 multi-turn conversations, 13 total turns, each
turn annotated with:
- `relevant_doc_ids` — ground-truth relevant document(s), **in context of
  the conversation so far** (several turns are only answerable correctly
  once prior turns are accounted for — that's the point).
- `answer_keywords` — a small set of facts/terms a correct answer should
  contain.

`run_eval.py` runs **all three modes independently** (each pipeline keeps
its own separate history) and computes:

| Metric | What it measures | Computed via |
|---|---|---|
| Recall@k | Was ≥1 relevant doc in the top-3? | exact ID match, free |
| Precision@k | What fraction of top-3 were relevant? | exact ID match, free |
| MRR | Reciprocal rank of first relevant doc | exact ID match, free |
| Keyword coverage | Fraction of reference keywords present in the generated answer | substring match, free |

All four are free — no LLM judge needed — so `run_eval.py` behaves
identically with or without an API key.

---

## Optional: LLM & real embeddings

By default (no environment variables set), the prototype uses:
- `RuleBasedRewriter` — heuristic, deterministic, free
- `ExtractiveGenerator` — sentence-overlap extraction, deterministic, free
- `LocalSVDEmbedder` — offline LSA, deterministic, free

Two independent opt-ins, each safe to enable separately:

```bash
# Claude-backed rewriting + generation
export ANTHROPIC_API_KEY=sk-ant-...

# Real neural embeddings (downloads all-MiniLM-L6-v2 on first use, ~80MB;
# requires the sentence-transformers package and internet access)
export RAG_USE_ST_EMBEDDINGS=1
pip install sentence-transformers

python run_demo.py
```

Both `LLMRewriter` and `LLMGenerator` catch API errors and silently fall
back to their offline counterparts, so a transient network/auth failure
never crashes the pipeline. `get_embedder()` does the same — falls back to
`LocalSVDEmbedder` if `sentence-transformers` isn't installed or the model
can't be downloaded.

Note: enabling the LLM generator changes generation for **all three** modes
equally (they share one generator), so it doesn't affect the
retrieval-focused ablation, only the fluency of final answer text.
Enabling real embeddings only affects `extended` mode (the only mode that
uses `HybridRetriever`).

---

## Assumptions & limitations

**Assumptions**
- The corpus is small (16 docs) and synthetic, chosen to make failure modes
  legible by hand rather than to demonstrate scale. Findings about *relative*
  behavior between modes should be treated as directionally suggestive, not
  as a claim that hybrid+rerank never helps — see the discussion above on
  why corpus size specifically may explain the `extended` regression, and
  why a larger corpus or a real embedding model might change the result.
- "Relevant document" ground truth in `eval_set.json` is single-annotator
  (me), not cross-validated — reasonable for a prototype, not rigorous
  enough for a production eval.

**Known limitations**
- **`extended` mode's embeddings are LSA by default, not a trained neural
  model.** This is a deliberate, documented tradeoff for offline/no-API-key
  operation (see [Optional: LLM & real embeddings](#optional-llm--real-embeddings)
  for the opt-in real-embeddings path), but it's also very likely the reason
  `extended` underperformed `rewrite` in this run — see the delta-2
  discussion above.
- **The reranker is a heuristic, not a model.** `HybridRetriever`'s optional
  rerank stage is token-overlap + phrase-match, not a trained cross-encoder.
  It demonstrates the reranking *stage* in the pipeline; swapping in a real
  cross-encoder (`sentence-transformers` `CrossEncoder`) or an
  LLM-as-reranker call would be a drop-in replacement (see the docstring in
  `src/retrieval.py`).
- **The rule-based rewriter is a heuristic, not a model.** It detects a fixed
  list of pronoun/continuation cues and splices in salient tokens from the
  previous turn; it doesn't understand the conversation, and can both
  under-trigger and over-trigger. `LLMRewriter` (Claude-backed) handles this
  more robustly when an API key is available.
- **The extractive generator can't synthesize across sentences.** It picks
  the most query-relevant sentence(s) verbatim; it cannot paraphrase or
  combine partial facts from multiple sentences into one.
- **Keyword-coverage answer scoring is a coarse proxy**, not a substitute for
  human or LLM-judge review — it can score a nonsensical-but-keyword-laden
  answer highly, and won't catch subtly wrong answers.
- **No persistence.** History lives in-process on the `ConversationalRAG`
  object; no database, session store, or multi-user support. This is a
  prototype, not a service.
- **All retrieval on `basic`/`rewrite` is still purely lexical.** Even with
  rewriting, `BasicRetriever`/TF-IDF cannot match a query to a document that
  expresses the same idea with entirely different words (see conv5/turn2 in
  the eval results: *"notified before it gets there"* never matches
  *"budget threshold alert"* under any tested configuration in this run,
  including `extended`) — a real semantic retriever tuned on more data would
  be the fix, not something this prototype currently demonstrates working.

---

## Project structure

```
rag-conversational/
├── README.md
├── AI_USAGE.md
├── requirements.txt
├── data/
│   ├── corpus.json        # 16 synthetic documents
│   └── eval_set.json       # 5 multi-turn conversations, 13 annotated turns
├── src/
│   ├── corpus.py             # document loading
│   ├── retrieval.py           # BasicRetriever, HybridRetriever
│   ├── embeddings.py           # LocalSVDEmbedder, SentenceTransformerEmbedder
│   ├── rewriter.py               # RuleBasedRewriter, LLMRewriter
│   ├── generator.py               # ExtractiveGenerator, LLMGenerator
│   ├── pipeline.py                 # ConversationalRAG (3-mode orchestration)
│   └── evaluate.py                  # metrics + evaluation runner + deltas
├── tests/                            # 29 unit/integration tests (pytest)
├── run_demo.py                        # scripted (3-way) + interactive CLI demo
├── run_eval.py                         # evaluation CLI, writes results/
└── results/
    ├── eval_results.json                # full machine-readable eval output
    └── eval_report.md                    # human-readable eval report
```
