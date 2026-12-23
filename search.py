import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from chunk import load_chunks

chunks = load_chunks("data/attention.pdf")
model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [c["text"] for c in chunks]
embeddings = model.encode(texts, normalize_embeddings=True)
print("embeddings shape:", embeddings.shape)

question = "What BLEU score did the model achieve on English to German translation?"
q = model.encode([question], normalize_embeddings=True)[0]

index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings.astype("float32"))
print("vectors in index:", index.ntotal)

scores, indices = index.search(q.reshape(1, -1).astype("float32"), k=3)

for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
    print(f"\n#{rank} score={score:.3f} page={chunks[idx]['page']}")
    print(chunks[idx]["text"][:300], "...")
