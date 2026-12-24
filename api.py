from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from retriever import HybridRetriever
from generate import answer_question

app = FastAPI(title="RAG Evaluation Lab")

# Allow the React dev server (port 5173) to call this API (port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Built once at startup: chunks, embeddings, FAISS + BM25 indexes
retriever = HybridRetriever("data/attention.pdf")


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest):
    answer, results = answer_question(retriever, req.question)
    return {"answer": answer, "chunks": results}
