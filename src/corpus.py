"""Load the document corpus used by the RAG prototype."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class Document:
    id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        """Title is folded into the text so title terms are searchable too."""
        return f"{self.title}. {self.text}"


def load_corpus(path: str = None) -> List[Document]:
    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "corpus.json"
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [Document(id=d["id"], title=d["title"], text=d["text"]) for d in raw]
