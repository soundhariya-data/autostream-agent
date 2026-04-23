import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class RAGEngine:

    def __init__(self, knowledge_base_path: str = "knowledgebase.json"):
        self.chunks = []
        self.vectorizer = None
        self.chunk_matrix = None
        
        self._load_and_chunk(knowledge_base_path)
        self._build_index()

    def _load_and_chunk(self, path: str):
        with open(path, "r") as f:
            data = json.load(f)

        for plan in data["plans"]:
            captions = "includes AI captions" if plan["ai_captions"] else "no AI captions"
            chunk = (
                f"{plan['name']}: Costs {plan['price']}. "
                f"Allows {plan['videos_per_month']} at {plan['resolution']} resolution. "
                f"Features: {captions}. Support: {plan['support']}."
            )
            self.chunks.append(chunk)

        for policy in data["policies"]:
            chunk = f"{policy['topic']}: {policy['detail']}"
            self.chunks.append(chunk)

        c = data["company"]
        chunk = f"{c['name']} — {c['tagline']}. {c['description']}"
        self.chunks.append(chunk)

        print(f"[RAG] Loaded {len(self.chunks)} knowledge chunks.")

    def _build_index(self):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.chunk_matrix = self.vectorizer.fit_transform(self.chunks)
        print(f"[RAG] Index built. Shape: {self.chunk_matrix.shape}")

    def retrieve(self, query: str, top_k: int = 3) -> str:
        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.chunk_matrix).flatten()
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        retrieved = []
        for idx in top_indices:
            if similarities[idx] > 0.0:
                retrieved.append(self.chunks[idx])

        if not retrieved:
            return "No specific information found in the knowledge base."
        
        return "\n\n".join(retrieved)