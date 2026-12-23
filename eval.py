import json
import faiss
from sentence_transformers import SentenceTransformer
from chunk import load_chunks

model = SentenceTransformer("all-MiniLM-L6-v2")
with open("questions.json") as f:
    questions = json.load(f)


def evaluate(chunk_size):
    chunks = load_chunks("data/attention.pdf",
                         chunk_size=chunk_size, overlap=chunk_size // 6)
    embeddings = model.encode([c["text"]
                              for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype("float32"))

    hits = 0
    rr_total = 0.0
    for item in questions:
        q = model.encode([item["question"]], normalize_embeddings=True)
        scores, indices = index.search(q.astype("float32"), k=3)
        pages = [chunks[i]["page"] for i in indices[0]]
        for r, page in enumerate(pages, start=1):
            if page in item["pages"]:
                hits += 1
                rr_total += 1 / r
                break
    return len(chunks), hits / len(questions), rr_total / len(questions)


print(f"{'chunk_size':>10} {'chunks':>7} {'Recall@3':>9} {'MRR':>6}")
for size in [300, 600, 1000]:
    n, recall, mrr = evaluate(size)
    print(f"{size:>10} {n:>7} {recall:>9.2f} {mrr:>6.3f}")
