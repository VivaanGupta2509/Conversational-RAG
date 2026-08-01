"""
Query rewriting turns a context-dependent follow-up ("what about that tier?")
into a standalone query the retriever can actually match against ("What about
the Enterprise tier for data retention?").

Two implementations, chosen automatically by get_rewriter():

RuleBasedRewriter (default, no API key required)
    Heuristic: if the current query contains an anaphora/ellipsis cue
    ("it", "that", "this", "those", "them", "one", or starts with
    "what about"/"does that"/"can I"/"and"/"how about" style continuations),
    splice in salient noun-phrase-ish terms pulled from the *previous*
    turn's query and the title of the document it retrieved. Otherwise the
    query is returned unchanged (it's probably already standalone).

LLMRewriter (used automatically if ANTHROPIC_API_KEY is set)
    Sends the recent conversation turns to Claude and asks for a rewritten,
    standalone query. Falls back to RuleBasedRewriter on any API error so
    the pipeline never breaks because of network/auth issues.
"""
import os
import re
from typing import List, Optional

from .corpus import Document

PRONOUN_CUES = {"it", "that", "this", "those", "them", "one", "there"}
CONTINUATION_STARTS = (
    "what about",
    "how about",
    "does that",
    "does it",
    "is that",
    "is it",
    "and ",
    "can i",
    "what if",
    "why not",
    "how often do i need to",
)

STOPWORDS = {
    "the", "a", "an", "is", "are", "for", "of", "to", "and", "what", "how",
    "does", "do", "i", "you", "your", "my", "in", "on", "with", "about",
    "that", "this", "it", "there", "those", "them", "one", "get", "can",
    "if", "not", "know", "should", "need",
}


def _needs_rewriting(query: str) -> bool:
    lowered = query.lower().strip()
    if any(lowered.startswith(c) for c in CONTINUATION_STARTS):
        return True
    tokens = set(re.findall(r"[a-z']+", lowered))
    return bool(tokens & PRONOUN_CUES)


def _salient_terms(text: str, limit: int = 4) -> List[str]:
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    salient = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    # de-duplicate while preserving order
    seen = []
    for t in salient:
        if t not in seen:
            seen.append(t)
    return seen[:limit]


class RuleBasedRewriter:
    name = "rule-based (heuristic pronoun/ellipsis resolution using prior turn)"

    def rewrite(self, query: str, history: List[dict]) -> str:
        if not history or not _needs_rewriting(query):
            return query

        last_turn = history[-1]
        prior_terms = _salient_terms(last_turn.get("rewritten_query", last_turn.get("query", "")))
        if last_turn.get("retrieved"):
            prior_terms += _salient_terms(last_turn["retrieved"][0]["title"])

        # de-dup again after combining
        seen, context_terms = [], []
        for t in prior_terms:
            if t not in seen:
                seen.append(t)
                context_terms.append(t)
        context_terms = context_terms[:5]

        if not context_terms:
            return query

        return f"{query} (regarding: {' '.join(context_terms)})"


class LLMRewriter:
    name = "LLM (Claude) conversational query rewriting"

    def __init__(self, model: str = "claude-sonnet-4-6"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.fallback = RuleBasedRewriter()

    def rewrite(self, query: str, history: List[dict]) -> str:
        if not history:
            return query
        try:
            transcript = "\n".join(
                f"User: {h['query']}\nAssistant: {h.get('answer', '')}" for h in history[-3:]
            )
            prompt = (
                "Given this conversation history and a follow-up question, rewrite the "
                "follow-up into a fully standalone question that makes sense without the "
                "history. Preserve the original intent. Reply with ONLY the rewritten "
                f"question, nothing else.\n\nHistory:\n{transcript}\n\nFollow-up: {query}"
            )
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=100,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
            return text or query
        except Exception:
            # Never let a rewriting failure break the pipeline.
            return self.fallback.rewrite(query, history)


def get_rewriter():
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return LLMRewriter()
        except Exception:
            pass
    return RuleBasedRewriter()
