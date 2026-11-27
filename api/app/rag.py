"""Lightweight retrieval over the counter-UAS knowledge base.

TF-IDF (scikit-learn) over markdown sections — no embedding model to download,
so retrieval is instant and fully offline. Returns the most relevant passages
to ground the assistant's answers.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOWLEDGE_DIR = Path(
    os.getenv("KNOWLEDGE_DIR", Path(__file__).resolve().parents[2] / "knowledge")
)


def _load_sections() -> list[dict]:
    sections: list[dict] = []
    for md in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        for block in re.split(r"\n(?=## )", text):
            block = block.strip()
            if not block or block.startswith("# "):
                continue
            title = block.splitlines()[0].lstrip("# ").strip()
            sections.append({"title": title, "text": block, "source": md.name})
    return sections


class KnowledgeBase:
    def __init__(self) -> None:
        self.sections = _load_sections()
        corpus = [s["text"] for s in self.sections] or ["counter-uas"]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not query.strip() or not self.sections:
            return self.sections[:k]
        q = self.vectorizer.transform([query])
        sims = cosine_similarity(q, self.matrix)[0]
        order = sims.argsort()[::-1][:k]
        return [{**self.sections[i], "score": float(sims[i])} for i in order if sims[i] > 0]
