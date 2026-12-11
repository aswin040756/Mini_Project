import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_KB_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"


class KnowledgeRetriever:
    """TF-IDF cosine-similarity retriever over the student-help knowledge base."""

    def __init__(self, kb_path: Optional[str] = None) -> None:
        resolved = Path(kb_path or os.getenv("KNOWLEDGE_BASE_PATH", str(DEFAULT_KB_PATH)))
        self.kb_path = resolved
        self.documents: List[Dict[str, Any]] = []
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.doc_matrix = None
        self._load_and_index()

    def _load_and_index(self) -> None:
        if not self.kb_path.exists():
            self.documents = []
            self.doc_matrix = None
            return

        with self.kb_path.open("r", encoding="utf-8") as f:
            self.documents = json.load(f)

        if not self.documents:
            self.doc_matrix = None
            return

        corpus = [
            f"{doc['title']} {doc['category']} {doc['content']}"
            for doc in self.documents
        ]
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def count(self) -> int:
        return len(self.documents)

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.03) -> List[Dict[str, Any]]:
        if not self.documents or self.doc_matrix is None or not query.strip():
            return []

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
        ranked_indices = scores.argsort()[::-1]

        results: List[Dict[str, Any]] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score < min_score:
                continue
            doc = self.documents[int(idx)]
            content = doc["content"]
            snippet = content if len(content) <= 220 else content[:217].rstrip() + "..."
            results.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "category": doc["category"],
                    "score": round(score, 4),
                    "snippet": snippet,
                    "content": content,
                }
            )
        return results


_retriever_instance: Optional[KnowledgeRetriever] = None


def get_retriever() -> KnowledgeRetriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = KnowledgeRetriever()
    return _retriever_instance
