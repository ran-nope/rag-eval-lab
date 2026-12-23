import re
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from chunk import load_chunks_sentences


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    def __init__(self, pdf_path):
        self.chunks = load_chunks_sentences(pdf_path, max_chars=300)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = self.model.encode(
            [c["text"] for c in self.chunks], normalize_embeddings=True
        )
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings.astype("float32"))
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def search(self, query, k=3):
        q = self.model.encode([query], normalize_embeddings=True)
        _, dense_idx = self.index.search(q.astype("float32"), 10)
        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_idx = np.argsort(bm25_scores)[::-1][:10]

        votes = {}
        for rank, i in enumerate(dense_idx[0], start=1):
            votes[int(i)] = votes.get(int(i), 0) + 1 / (60 + rank)
        for rank, i in enumerate(bm25_idx, start=1):
            votes[int(i)] = votes.get(int(i), 0) + 1 / (60 + rank)

        top = sorted(votes, key=votes.get, reverse=True)[:k]
        return [self.chunks[i] for i in top]
