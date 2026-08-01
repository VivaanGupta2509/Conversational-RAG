# Conversational RAG Prototype: Basic vs. Improved Retrieval

A small, fully self-contained conversational RAG (retrieval-augmented generation)
prototype over a synthetic document set, built to compare a **basic** retrieval
approach against an **improved** one that adds **conversational query rewriting**,
**hybrid (TF-IDF + BM25) retrieval**, and a **lexical reranking** stage.

It runs entirely offline with zero API keys by default (a mock/fallback mode),
and can optionally use Claude for query rewriting and answer generation if
`ANTHROPIC_API_KEY` is set.

---

## TL;DR — run it

```bash
pip install -r requirements.txt

python run_demo.py          # multi-turn demo conversations, basic vs improved side-by-side
python run_eval.py          # full evaluation, writes results/eval_results.json + eval_report.md
python -m pytest tests/ -v  # unit + integration tests
```

No API key is required for any of the above. See [Optional: LLM mode](#optional-llm-mode)
to enable Claude-backed rewriting/generation.

---

## Why this design

The task explicitly asks to compare a basic approach against **one** improvement
(query rewriting, reranking, or hybrid retrieval). I implemented **all three**
together on the "improved" side, because in a real conversational RAG system
they compose naturally and address different failure modes:

- **Query rewriting** fixes the *input* problem: follow-up questions like
  *"How often do I need to rotate it?"* are meaningless to a retriever without
  conversation context.
- **Hybrid retrieval (TF-IDF + BM25)** fixes the *candidate generation*
  problem: TF-IDF cosine similarity and BM25 fail in different ways on short
  queries, so combining them is more robust than either alone.
- **Lexical reranking** fixes the *candidate ordering* problem: it rescues a
  correct-but-lower-ranked candidate using exact term/phrase overlap.

The **basic** pipeline deliberately omits all three: it's raw-query TF-IDF only,
with no history awareness. This isolates the effect of the "improved" bundle as
a whole. See [Assumptions & limitations](#assumptions--limitations) for why I
made this choice instead of isolating a single technique, and how you'd split
them apart if you wanted an ablation.

---

## Architecture

```
                    ┌─────────────────────────────────────────┐
                    │              ConversationalRAG            │
                    │  (src/pipeline.py)                        │
                    └─────────────────────────────────────────┘
 user query                 │
     │                      ▼
     │            ┌───────────────────┐   history (mode="improved" only)
     │            │  Rewriter          │◄──────────────────────────┐
     │            │  src/rewriter.py   │                            │
     │            └───────────────────┘                            │
     │                      │ rewritten / standalone query          │
     │                      ▼                                       │
     │            ┌───────────────────┐                             │
     │            │  Retriever         │                             │
     │            │  src/retrieval.py  │                             │
     │            │  basic: TF-IDF     │                             │
     │            │  improved: hybrid  │                             │
     │            │  TF-IDF+BM25       │                             │
     │            │  + lexical rerank  │                             │
     │            └───────────────────┘                             │
     │                      │ top-k docs                             │
     │                      ▼                                       │
     │            ┌───────────────────┐                             │
     │            │  Generator         │                             │
     │            │  src/generator.py  │                             │
     │            │  extractive (free) │                             │
     │            │  or Claude (opt.)  │                             │
     │            └───────────────────┘                             │
     │                      │ answer                                │
     └──────────────────────┴───────────────────────────────────────┘
                     turn appended to history
```

- **`src/corpus.py`** — loads the synthetic document set from `data/corpus.json`.
- **`src/retrieval.py`** — `BasicRetriever` (TF-IDF cosine, raw query only) and
  `HybridRerankRetriever` (TF-IDF+BM25 hybrid candidate generation, then
  lexical-overlap reranking).
- **`src/rewriter.py`** — `RuleBasedRewriter` (heuristic pronoun/ellipsis
  detection + prior-turn keyword injection, no API needed) and `LLMRewriter`
  (Claude-backed, used automatically if `ANTHROPIC_API_KEY` is set).
- **`src/generator.py`** — `ExtractiveGenerator` (sentence-overlap extraction
  from top docs, no API needed) and `LLMGenerator` (Claude-backed).
- **`src/pipeline.py`** — `ConversationalRAG` class: wires rewriter → retriever
  → generator together and tracks multi-turn history.
- **`src/evaluate.py`** — retrieval metrics (Recall@k, Precision@k, MRR) and a
  keyword-coverage answer-quality proxy; `run_evaluation()` runs both modes
  over `data/eval_set.json`.
- **`run_demo.py`** — CLI demo (scripted conversations or `--interactive`).
- **`run_eval.py`** — CLI evaluation runner, writes `results/`.

---

## Document set

`data/corpus.json` — 16 short synthetic documents describing a fictional cloud
platform, **NimbusStack** (pricing, security, API auth, regions, SLA, support,
data retention, compliance, networking, autoscaling, billing, backups,
onboarding, integrations, rate limits, incident response). It's synthetic (not
scraped) specifically so the whole prototype, corpus included, is
license-clean and reproducible without downloading anything.

The corpus is intentionally small (16 docs) so retrieval failures are easy to
inspect by hand — the point of this exercise is to show *how* and *why* the
two pipelines differ, not to demonstrate scale.

---

## Sample run: multi-turn conversation (from `python run_demo.py`)

**Conversation:** authentication → follow-up on rotation → follow-up on rate limits

```
Turn 1 — User: How does authentication work for the API?
  [basic]
    retrieved: d3(0.41), d15(0.14), d5(0.09)
    answer: NimbusStack's API supports two authentication methods: static API
    keys and OAuth2 client credentials. API keys are scoped to a single
    project and should be rotated every 90 days for security.
  [improved]
    retrieved: d3(0.58), d5(0.52), d15(0.32)
    answer: (same core answer, correctly grounded in d3)

Turn 2 — User: How often do I need to rotate it?
  [basic]
    retrieved: d1(0.00), d2(0.00), d3(0.00)      <-- all zero, no lexical signal
    answer: Starter is free for up to 2 projects and 1 team member.   <-- WRONG
  [improved]
    rewritten query -> "How often do I need to rotate it? (regarding:
                         authentication work api)"
    retrieved: d3(0.58), d14(0.13), d9(0.11)
    answer: ...should be rotated every 90 days for security.          <-- CORRECT

Turn 3 — User: Is there a rate limit I should know about?
  [basic]     retrieved: d15(0.45), ...   answer: correct (rate limits doc)
  [improved]  retrieved: d15(0.75), ...   answer: correct, higher-confidence score
```

This is the clearest illustration of the whole exercise: on turn 2, the bare
query *"How often do I need to rotate it?"* shares essentially no vocabulary
with any document once "authentication"/"API"/"key" are absent, so
`BasicRetriever` returns near-zero-similarity noise and the extractive
generator confabulates an answer from the wrong document. The improved
pipeline's rewriter injects context terms from the previous turn
(`authentication`, `api`) before retrieval runs, which recovers the correct
document.

Full output for all three demo conversations is reproduced in
[`results/eval_report.md`](results/eval_report.md) and can be regenerated any
time with `python run_demo.py`.

---

## Evaluation

### Methodology

`data/eval_set.json` contains 5 short multi-turn conversations (13 turns
total), each turn annotated with:
- `relevant_doc_ids` — ground-truth relevant document(s) for that turn, **in
  context of the conversation so far** (several turns are only answerable
  correctly once prior turns are taken into account — that's the point).
- `answer_keywords` — a small set of facts/terms a correct answer should
  contain.

`run_eval.py` runs **both** pipelines independently over every conversation
(each pipeline keeps its own history) and computes:

| Metric | What it measures | Computed via |
|---|---|---|
| Recall@k | Was ≥1 relevant doc in the top-3? | exact ID match, free |
| Precision@k | What fraction of top-3 were relevant? | exact ID match, free |
| MRR | Reciprocal rank of first relevant doc | exact ID match, free |
| Keyword coverage | Fraction of reference keywords present in the generated answer | substring match, free |

All four are computed with zero external dependencies or cost, so `run_eval.py`
works identically with or without an API key.

### Results (this run, `python run_eval.py`, extractive generator)

| Metric | Basic | Improved |
|---|---|---|
| Recall@3 | 0.846 | 0.846 |
| Precision@3 | 0.308 | 0.308 |
| MRR | 0.795 | **0.808** |
| Keyword coverage | 0.590 | **0.692** |

Full per-turn breakdown: [`results/eval_report.md`](results/eval_report.md) /
[`results/eval_results.json`](results/eval_results.json).

**Honest reading of these numbers:** Recall@3 and Precision@3 come out *tied*
in aggregate. That's not a bug in the eval — it's because most of the 13 eval
turns are either standalone questions (both pipelines handle those equally
well) or short conversations where the ambiguous follow-up still happens to
share enough vocabulary with the right doc for TF-IDF to find it by luck.
The real signal is in the **per-turn detail**, where the improved pipeline:

- **fixes** conv3/turn2 ("What happens if you don't meet it?" after asking
  about the uptime guarantee) — basic returns recall=0 (retrieves unrelated
  pricing/security docs with score 0.0), improved correctly retrieves the SLA
  doc.
- **does not fix, and is not expected to fix**, conv5/turn2 ("Can I get
  notified before it gets there?" — asking about billing alerts after a
  question about autoscaling triggers) — this follow-up shares almost no
  vocabulary with the target doc even after rewriting, because "notified",
  "before", and "gets there" don't lexically resemble "budget alert
  threshold". Both pipelines fail this one. This is a real limitation of
  lexical (as opposed to semantic/embedding) retrieval — see
  [Limitations](#assumptions--limitations).
- **regresses slightly** on conv4/turn2 ("Does that also apply to backups?")
  — the rewriter's injected context terms (from the regions question) pull in
  irrelevant docs (`d9`, `d7`) ahead of the correct backup-policy doc (`d12`),
  which basic actually got right by chance because "backups" alone is a
  strong enough TF-IDF signal on its own. This is a real, reproducible
  regression, not cherry-picked — it's included in the eval set on purpose.

Where the improved pipeline reliably wins is **MRR and keyword coverage**:
even in cases where both pipelines eventually retrieve the right document, the
improved pipeline tends to rank it higher and the generator's answers cover
more of the expected facts, because the hybrid+rerank stage surfaces the
correct document with a clearer score margin over distractors (compare
`d3(0.00)` un-differentiated ties in basic mode vs. `d3(0.58)` in improved
mode above).

### Structured validation checklist

In addition to the automated metrics above, `tests/` encodes these as
pass/fail assertions so the improvement doesn't silently regress:

- [x] Basic retriever finds the right doc for an unambiguous standalone query
- [x] Improved retriever finds the right doc for an unambiguous standalone query
- [x] Basic retriever demonstrably fails (near-zero score) on a bare
      pronoun-only follow-up with no context
- [x] Rule-based rewriter is a no-op on standalone queries (doesn't
      over-rewrite)
- [x] Rule-based rewriter is a no-op when there's no history yet
- [x] Rule-based rewriter injects prior-turn context terms on an ambiguous
      follow-up
- [x] Full pipeline: improved mode recovers a follow-up that basic mode gets
      wrong (conv3/turn2 case)
- [x] Conversation history accumulates correctly across turns
- [x] `reset()` clears history
- [x] All four evaluation metric functions produce values in `[0, 1]` on known
      inputs
- [x] End-to-end evaluation run produces a summary for both modes without
      raising

Run with: `python -m pytest tests/ -v` (18 tests, all passing as of this
writing).

---

## Optional: LLM mode

By default (no `ANTHROPIC_API_KEY` set), the prototype uses:
- `RuleBasedRewriter` for query rewriting (heuristic, deterministic, free)
- `ExtractiveGenerator` for answer generation (sentence-overlap extraction,
  deterministic, free)

If you export `ANTHROPIC_API_KEY`, both `get_rewriter()` (in `src/rewriter.py`)
and `get_generator()` (in `src/generator.py`) automatically switch to
Claude-backed implementations (`LLMRewriter`, `LLMGenerator`) — no code
changes needed:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python run_demo.py
```

Both LLM-backed classes catch API errors and fall back to their offline
counterparts, so a transient network/auth failure never crashes the pipeline
— it just silently degrades to the deterministic fallback for that call.

Note: enabling the LLM generator changes the *generation* step for **both**
basic and improved modes equally (both pipelines share the same generator),
so it doesn't affect the basic-vs-improved retrieval comparison, only the
fluency of the final answer text.

---

## Assumptions & limitations

**Assumptions**
- The corpus is small (16 docs) and synthetic, chosen to make failure modes
  legible by hand rather than to demonstrate scale. Findings about *relative*
  behavior (basic vs. improved) should transfer to larger corpora; absolute
  metric values will not.
- "Relevant document" ground truth in `eval_set.json` is single-annotator
  (me), not cross-validated — reasonable for a prototype, not rigorous enough
  for a production eval.
- I bundled all three suggested improvements (rewriting + hybrid + rerank)
  into one "improved" pipeline rather than isolating just one, because they
  address distinct, complementary failure modes (see
  [Why this design](#why-this-design)). If you need a strict single-variable
  ablation, `src/retrieval.py`'s `HybridRerankRetriever` can be swapped for a
  plain `BasicRetriever` while keeping `rewriter.py` active (or vice versa) —
  the `ConversationalRAG` constructor in `src/pipeline.py` is the place to do
  that.

**Known limitations**
- **Lexical, not semantic, retrieval.** Both retrievers are lexical (TF-IDF /
  BM25 / token overlap). Neither can match a query to a document that
  expresses the same idea with different words (e.g. "notified before it gets
  there" vs. "budget threshold alert" — see conv5/turn2 in the eval results).
  A real embedding-based retriever (sentence-transformers, or an API
  embedding model) would likely fix this class of failure, but was left out
  to keep the prototype dependency-free and runnable with no API key or model
  download.
- **The reranker is a heuristic, not a model.** `HybridRerankRetriever`'s
  rerank stage is token-overlap + phrase-match, not a trained cross-encoder.
  It's a placeholder that demonstrates the reranking *stage* in the pipeline;
  swapping in a real cross-encoder (e.g. `sentence-transformers` CrossEncoder)
  or an LLM-as-reranker call would be a drop-in replacement — see the
  docstring in `src/retrieval.py`.
- **The rule-based rewriter is a heuristic, not a model.** It detects a fixed
  list of pronoun/continuation cues and splices in salient tokens from the
  previous turn; it doesn't understand the conversation. It can both
  under-trigger (missed ambiguity it doesn't recognize) and over-trigger
  (adding noisy context terms, as seen in the conv4/turn2 regression above).
  The `LLMRewriter` fallback (Claude-backed) handles this more robustly when
  an API key is available.
- **The extractive generator can't synthesize across sentences.** It picks
  the most query-relevant sentence(s) verbatim from the top doc(s); it cannot
  paraphrase, combine partial facts from multiple sentences into one, or
  answer a question the retrieved text only implies rather than states.
- **Keyword-coverage answer scoring is a coarse proxy.** It will score an
  answer highly if it happens to mention the right keywords even in a
  nonsensical sentence, and won't catch subtly wrong answers that omit the
  specific keyword list. It's included as a fast, free, reproducible signal —
  not a substitute for human or LLM-judge review. `src/evaluate.py` documents
  a hook for an optional LLM-judge pass; this wasn't required for the offline
  mock-mode requirement, so it isn't wired into `run_eval.py` by default.
- **No persistence.** Conversation history lives in-process
  (`ConversationalRAG.history`); there's no database, session store, or
  multi-user support. This is a prototype, not a service.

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
│   ├── corpus.py            # document loading
│   ├── retrieval.py          # BasicRetriever, HybridRerankRetriever
│   ├── rewriter.py            # RuleBasedRewriter, LLMRewriter
│   ├── generator.py            # ExtractiveGenerator, LLMGenerator
│   ├── pipeline.py              # ConversationalRAG orchestration
│   └── evaluate.py               # metrics + evaluation runner
├── tests/                         # 18 unit/integration tests (pytest)
├── run_demo.py                     # scripted + interactive CLI demo
├── run_eval.py                      # evaluation CLI, writes results/
└── results/
    ├── eval_results.json            # full machine-readable eval output
    └── eval_report.md                 # human-readable eval report
```
