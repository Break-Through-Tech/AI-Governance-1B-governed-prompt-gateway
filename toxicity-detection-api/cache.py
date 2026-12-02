from threading import Lock

import faiss
import numpy as np


class SemanticCache:
    def __init__(self, threshold=0.90):
        self.encoder = None
        self._lock = Lock()

        # Store query embeddings
        self.index = faiss.IndexFlatIP(384)

        # Store original queries and their results
        self.queries = []
        self.results = []
        self.scopes = []

        # Minimum similarity required for a cache hit
        self.threshold = threshold

    def get_embedding(self, query):
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        embedding = self.encoder.encode(
            [query],
            normalize_embeddings=True
        )

        return np.asarray(embedding, dtype="float32")

    def lookup(self, query):
        """Return the result using the standalone cache's original API."""
        return self.lookup_with_score(query)[0]

    def lookup_with_score(self, query, *, scope=None, threshold=None):
        with self._lock:
            if scope not in self.scopes:
                return None, 0.0
            embedding = self.get_embedding(query)
            scores, indices = self.index.search(embedding, self.index.ntotal)
            cutoff = self.threshold if threshold is None else threshold
            for score, index in zip(scores[0], indices[0]):
                if index >= 0 and self.scopes[index] == scope and np.isfinite(score):
                    similarity = max(-1.0, min(1.0, float(score)))
                    result = self.results[index] if similarity >= cutoff else None
                    return result, similarity
            return None, 0.0

    def store(self, query, result, *, scope=None):
        with self._lock:
            embedding = self.get_embedding(query)
            self.index.add(embedding)
            self.queries.append(query)
            self.results.append(result)
            self.scopes.append(scope)
