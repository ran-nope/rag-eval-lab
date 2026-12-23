import json
import re
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from chunk import load_chunks

CHUNK_SIZE = 300
chunks = load_chunks("data/attention.pdf",
                     chunk_size=CHUNK_SIZE, overlap=CHUNK_SIZE // 6)
texts = [c["text"] for c in chunks]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


bm25 = BM25Okapi([tokenize(t) for t in texts])

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts, normalize_embeddings=True)
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings.astype("float32"))

with open("questions.json") as f:
    questions = json.load(f)


def dense_top(question, k=10):
    q = model.encode([question], normalize_embeddings=True)
    scores, indices = index.search(q.astype("float32"), k=k)
    return list(indices[0])


def bm25_top(question, k=10):
    scores = bm25.get_scores(tokenize(question))
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]


def hybrid_top(question, k=10):
    fused = {}
    for ranking in [dense_top(question, k), bm25_top(question, k)]:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0) + 1 / (60 + rank)
    return sorted(fused, key=fused.get, reverse=True)[:k]


def evaluate(method):
    hits = 0
    rr_total = 0.0
    for item in questions:
        top3 = method(item["question"])[:3]
        pages = [chunks[i]["page"] for i in top3]
        for r, page in enumerate(pages, start=1):
            if page in item["pages"]:
                hits += 1
                rr_total += 1 / r
                break
    return hits / len(questions), rr_total / len(questions)


for name, method in [("dense", dense_top), ("bm25", bm25_top), ("hybrid", hybrid_top)]:
    recall, mrr = evaluate(method)
    print(f"{name:>7}  Recall@3 {recall:.2f}  MRR {mrr:.3f}")
