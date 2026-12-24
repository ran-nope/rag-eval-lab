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
- Character-based chunking cuts mid-sentence; 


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
Sentence-aware chunking (whole sentences packed to ~300 chars, no
overlap; 165 chunks, avg 238 chars):

| Method | Recall@3 | MRR   |
|--------|---------:|------:|
| Dense  | 0.93     | 0.822 |
| BM25   | 0.87     | 0.783 |
| Hybrid | 0.93     | 0.861 |

- **Sentence-aware chunking moved the parts, not the whole.** Dense
  recall rose (0.87 → 0.93) while BM25 fell on both metrics, likely
  because removing overlap leaves boundary terms in only one chunk.
  Hybrid was identical (0.93 / 0.861) under both chunking strategies.

Generation (qwen2.5:1.5b via Ollama, hybrid retrieval, temperature 0;
30 answerable + 5 unanswerable questions):

| Metric | Result |
|--------|-------:|
| Citation present | 27/30 |
| Citation points to a retrieved page | 27/30 |
| Abstained on answerable | 2/30 |
| Abstained on unanswerable | 5/5 |
| Fully correct (manual judgement) | 18/30 |
| Partially correct | 7/30 |
| Wrong | 3/30 |

- **The model copied the prompt's example citation.** With the format
  shown as "[p. 3]", all 3 invalid citations were literally [p. 3].
  Changing the example to "[p. N]" eliminated invalid citations
  (24/30 → 27/30 valid). Small models copy concrete examples,
  including the parts you didn't mean as content.
- **Tables break sentence-aware chunking.** The ablation table has no
  sentence breaks, so it became one 627-char chunk. Both parameter
  questions (65M/213M, inside that table) abstained: one retrieved
  the table but the model couldn't parse the number soup, the other
  never retrieved it. Numeric extraction from clean sentences was
  near-perfect; conceptual answers were vague paraphrases.

### Run the app

Backend (with Ollama running and `qwen2.5:1.5b` pulled):

​```powershell
uvicorn api:app --reload
​```

Frontend, in a second terminal:

​```powershell
cd frontend
npm install
npm run dev
​```

Then open http://localhost:5173 — ask a question, see the cited answer, the retrieved chunks, and the evaluation dashboard.
## Roadmap

- [x] Sentence-aware chunking comparison
- [x] Answer-span labels and a larger question set
- [x] Local LLM generation (Ollama) with citation faithfulness checks
- [x] FastAPI + React interface with an evaluation dashboard