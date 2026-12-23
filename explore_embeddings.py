from sentence_transformers import SentenceTransformer
import numpy as np
model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "The cat sat on the mat",
    "A kitten was resting on the rug",
    "Stock prices rose sharply today",
    "How do I reset my password?",
]
embeddings = model.encode(sentences, normalize_embeddings=True)
print("shape:", embeddings.shape)

similarity = embeddings @ embeddings.T
np.set_printoptions(precision=3, suppress=True)
print(similarity)
