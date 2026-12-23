# RAG Evaluation Lab

Most "chat with your PDF" demos never check whether retrieval actually
finds the right passage. This project does: it builds a small retrieval
pipeline over a research paper and measures it against 30 hand-labelled
questions, comparing chunk sizes and retrieval methods instead of
guessing.

Everything runs locally with free tools — no paid APIs.

## How it works

1. **Extract** — `pypdf` pulls text page by page, keeping page numbers
   so every chunk carries a citation.
2. **Chunk** — pages are split into overlapping character windows
   (overlap = chunk_size / 6), so sentences cut at a boundary still
   appear whole in the next chunk.
3. **Retrieve** — three methods over the same chunks:
   - Dense: `all-MiniLM-L6-v2` embeddings (384-dim, normalized)
     searched with FAISS `IndexFlatIP` (inner product = cosine
     similarity for normalized vectors)
   - BM25: classic keyword scoring via `rank-bm25`
   - Hybrid: Reciprocal Rank Fusion of the dense and BM25 rankings
4. **Evaluate** — 30 questions labelled with the page(s) containing
   the answer (`questions.json`), scored with Recall@3 and MRR.

The test document is *Attention Is All You Need* (Vaswani et al.,
arXiv:1706.03762) — 15 pages, downloaded separately, not committed.

## Results

Chunk size (dense retrieval, 30 questions):

| Chunk size | Chunks | Recall@3 | MRR   |
|-----------:|-------:|---------:|------:|
| 300 chars  | 164    | 0.87     | 0.850 |
| 600 chars  | 85     | 0.87     | 0.772 |
| 1000 chars | 52     | 0.90     | 0.767 |

Retrieval method (300-char chunks, 30 questions):

| Method | Recall@3 | MRR   |
|--------|---------:|------:|
| Dense  | 0.87     | 0.850 |
| BM25   | 0.90     | 0.806 |
| Hybrid | 0.93     | 0.861 |

## Findings

- **Chunk size is a tradeoff, not a winner.** 1000-char chunks find
  the right page most often (Recall@3 0.90), but 300-char chunks rank
  it highest when found (MRR 0.850). Which matters depends on what
  consumes the results: an LLM reading all top-3 chunks wants recall;
  a single shown citation wants ranking. 600 chars was worst on MRR
  with no recall advantage.
- **BM25 beat dense retrieval on recall** (0.90 vs 0.87). The
  questions contain exact technical terms (BLEU, P100, byte-pair)
  where keyword matching is hard to beat.
- **Hybrid was best on both metrics** (0.93 / 0.861). Dense and BM25
  fail on different questions, so fusing their rankings covers both.
- Short factual answers buried in dense paragraphs (dropout rate,
  label smoothing) were the hardest to retrieve — results tables
  mentioning the same terms outranked the sections defining them.

## Limitations

- One document, 30 questions. Differences of 0.03 in Recall@3 are a
  single question flipping, so treat rankings as directional.
- Labels are page-level: a retrieved chunk on the correct page may
  still not contain the answer. Answer-span labels would be stricter.
- Character-based chunking cuts mid-sentence; sentence-aware chunking
  is untested.
- No generation step yet — this measures retrieval only, which is the
  part most RAG demos skip.

## Run it

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
mkdir data
Invoke-WebRequest -Uri "https://arxiv.org/pdf/1706.03762v7" -OutFile "data\attention.pdf"
python eval.py        # chunk-size sweep
python bm25_eval.py   # dense vs BM25 vs hybrid
```

## Roadmap

- [ ] Sentence-aware chunking comparison
- [ ] Answer-span labels and a larger question set
- [ ] Local LLM generation (Ollama) with citation faithfulness checks
- [ ] FastAPI + React interface with an evaluation dashboard