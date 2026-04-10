"""
memory/vector_store.py
----------------------
Lightweight in-memory semantic store for problem and concept retrieval.
Uses TF-IDF-style bag-of-words similarity (no external ML dependencies).
Falls back to keyword overlap if numpy is unavailable.

For a full production system, replace with ChromaDB or FAISS.
"""

import math
import re
from typing import List, Dict, Tuple, Optional
from collections import Counter
from utils.helpers import load_problems, load_knowledge_base, normalize_query
from utils.logger import app_logger


class VectorStore:
    """
    Lightweight TF-IDF vector store for semantic problem retrieval.

    Documents stored: all problems (title + description + tags)
    Query: user's natural language input

    Returns ranked list of most relevant problems/concepts.

    Note: This is a simplified offline implementation.
    For production, swap with ChromaDB, FAISS, or sentence-transformers.
    """

    def __init__(self):
        """Build the document corpus and TF-IDF index."""
        self._documents: List[Dict] = []   # {id, title, text, source}
        self._tfidf_matrix: List[Dict[str, float]] = []
        self._idf: Dict[str, float] = {}
        self._build_index()

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def _build_index(self) -> None:
        """Load problems and concepts, build TF-IDF index."""
        # Load problems
        problems = load_problems()
        for p in problems:
            text = " ".join([
                p.get("title", ""),
                p.get("description", ""),
                " ".join(p.get("tags", [])),
                " ".join(p.get("patterns", [])),
                " ".join(p.get("hints", []))
            ])
            self._documents.append({
                "id": p.get("id", ""),
                "title": p.get("title", ""),
                "text": normalize_query(text),
                "source": "problem",
                "difficulty": p.get("difficulty", ""),
                "patterns": p.get("patterns", [])
            })

        # Load knowledge base concepts
        kb = load_knowledge_base()
        for concept in kb.get("concepts", []):
            text = " ".join([
                concept.get("topic", ""),
                " ".join(concept.get("key_points", [])),
                " ".join(concept.get("common_tricks", [])),
                " ".join(concept.get("subtopics", []))
            ])
            self._documents.append({
                "id": concept.get("id", ""),
                "title": concept.get("topic", ""),
                "text": normalize_query(text),
                "source": "concept",
                "difficulty": "",
                "patterns": []
            })

        # Build TF-IDF
        self._compute_tfidf()
        app_logger.info(f"VectorStore built | {len(self._documents)} documents indexed")

    def _tokenize(self, text: str) -> List[str]:
        """Simple whitespace tokenizer after normalization."""
        return [w for w in text.split() if len(w) > 2]

    def _tf(self, tokens: List[str]) -> Dict[str, float]:
        """Compute term frequency for a document."""
        if not tokens:
            return {}
        counts = Counter(tokens)
        total = len(tokens)
        return {word: count / total for word, count in counts.items()}

    def _compute_tfidf(self) -> None:
        """Build TF-IDF vectors for all documents."""
        N = len(self._documents)
        if N == 0:
            return

        # Compute document frequency for each term
        df: Dict[str, int] = Counter()
        all_tokens = []
        for doc in self._documents:
            tokens = self._tokenize(doc["text"])
            all_tokens.append(tokens)
            for word in set(tokens):
                df[word] += 1

        # Compute IDF: log(N / df)
        self._idf = {
            word: math.log((N + 1) / (count + 1)) + 1.0
            for word, count in df.items()
        }

        # Compute TF-IDF vector for each document
        self._tfidf_matrix = []
        for tokens in all_tokens:
            tf = self._tf(tokens)
            tfidf = {word: tf_val * self._idf.get(word, 1.0) for word, tf_val in tf.items()}
            self._tfidf_matrix.append(tfidf)

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_filter: Optional[str] = None
    ) -> List[Dict]:
        """
        Search for documents most relevant to the query.

        Args:
            query: Natural language search query.
            top_k: Number of results to return.
            source_filter: Optional filter — "problem" or "concept".

        Returns:
            List of dicts with keys: id, title, source, score, difficulty, patterns.
        """
        normalized = normalize_query(query)
        query_tokens = self._tokenize(normalized)
        if not query_tokens:
            return []

        # Build query TF-IDF vector
        query_tf = self._tf(query_tokens)
        query_vec = {
            word: tf_val * self._idf.get(word, 1.0)
            for word, tf_val in query_tf.items()
        }

        # Cosine similarity with each document
        scores: List[Tuple[int, float]] = []
        for idx, doc_vec in enumerate(self._tfidf_matrix):
            if source_filter and self._documents[idx]["source"] != source_filter:
                continue
            sim = self._cosine_similarity(query_vec, doc_vec)
            scores.append((idx, sim))

        # Sort and return top_k
        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in scores[:top_k]:
            doc = self._documents[idx].copy()
            doc["score"] = round(score, 4)
            results.append(doc)

        return results

    def search_problems(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search only in problems corpus."""
        return self.search(query, top_k=top_k, source_filter="problem")

    def search_concepts(self, query: str, top_k: int = 3) -> List[Dict]:
        """Search only in knowledge base concepts."""
        return self.search(query, top_k=top_k, source_filter="concept")

    def _cosine_similarity(
        self,
        vec_a: Dict[str, float],
        vec_b: Dict[str, float]
    ) -> float:
        """
        Compute cosine similarity between two TF-IDF vectors.

        Args:
            vec_a: Query vector.
            vec_b: Document vector.

        Returns:
            Float similarity in [0.0, 1.0].
        """
        if not vec_a or not vec_b:
            return 0.0

        # Dot product (only shared terms)
        dot = sum(vec_a[w] * vec_b.get(w, 0.0) for w in vec_a)

        # Magnitudes
        mag_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
        mag_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))

        if mag_a == 0 or mag_b == 0:
            return 0.0

        return dot / (mag_a * mag_b)