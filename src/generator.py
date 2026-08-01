"""
Answer generation from retrieved documents.

ExtractiveGenerator (default, no API key required)
    Picks the sentence(s) from the top retrieved doc(s) with the highest
    token overlap with the query and stitches them into a short templated
    answer with a citation. This is intentionally simple and fully
    deterministic/offline so the whole prototype runs with zero external
    dependencies or cost.

LLMGenerator (used automatically if ANTHROPIC_API_KEY is set)
    Sends the retrieved passages + conversation history to Claude and asks
    for a grounded answer. Falls back to ExtractiveGenerator on any API
    error.
"""
import os
import re
from typing import List

from .corpus import Document
from .retrieval import RetrievalResult


def _split_sentences(text: str) -> List[str]:
    # Good enough for our synthetic, well-punctuated corpus.
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _best_sentences(query: str, doc: Document, max_sentences: int = 2) -> List[str]:
    q_tokens = set(re.findall(r"[a-zA-Z']+", query.lower()))
    sentences = _split_sentences(doc.text)
    scored = []
    for s in sentences:
        s_tokens = set(re.findall(r"[a-zA-Z']+", s.lower()))
        overlap = len(q_tokens & s_tokens)
        scored.append((overlap, s))
    scored.sort(key=lambda pair: -pair[0])
    top = [s for overlap, s in scored[:max_sentences] if overlap > 0]
    if not top:  # nothing overlapped lexically; fall back to the first sentence
        top = sentences[:1]
    return top


class ExtractiveGenerator:
    name = "extractive (offline, no API key)"

    def generate(self, query: str, docs_by_id: dict, retrieved: List[RetrievalResult]) -> str:
        if not retrieved:
            return "I couldn't find anything relevant to that in the documentation."

        top = retrieved[0]
        top_doc = docs_by_id[top.doc_id]
        sentences = _best_sentences(query, top_doc)
        answer = " ".join(sentences)

        # If the second result is close in score, mention it too (helps with
        # cross-document follow-ups like conv3 turn 3 which spans two docs).
        extra = ""
        if len(retrieved) > 1 and retrieved[1].score > 0.4 * (top.score or 1e-9):
            second_doc = docs_by_id[retrieved[1].doc_id]
            extra_sentences = _best_sentences(query, second_doc, max_sentences=1)
            if extra_sentences and extra_sentences[0] not in answer:
                extra = " " + extra_sentences[0]

        citation = ", ".join(dict.fromkeys([r.title for r in retrieved[:2]]))
        return f"{answer}{extra} (Source: {citation})"


class LLMGenerator:
    name = "LLM (Claude) grounded generation"

    def __init__(self, model: str = "claude-sonnet-4-6"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model
        self.fallback = ExtractiveGenerator()

    def generate(self, query: str, docs_by_id: dict, retrieved: List[RetrievalResult]) -> str:
        if not retrieved:
            return "I couldn't find anything relevant to that in the documentation."
        try:
            context = "\n\n".join(
                f"[{r.title}]\n{docs_by_id[r.doc_id].text}" for r in retrieved
            )
            prompt = (
                "Answer the user's question using ONLY the information in the context "
                "below. Be concise (1-3 sentences). If the context doesn't contain the "
                f"answer, say so.\n\nContext:\n{context}\n\nQuestion: {query}"
            )
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
            return text or self.fallback.generate(query, docs_by_id, retrieved)
        except Exception:
            return self.fallback.generate(query, docs_by_id, retrieved)


def get_generator():
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return LLMGenerator()
        except Exception:
            pass
    return ExtractiveGenerator()
