# RAG Evaluation Lab

[![CI](https://github.com/ran-nope/rag-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ran-nope/rag-eval-lab/actions/workflows/ci.yml)

Most "chat with your PDF" demos never check whether retrieval actually finds the right passage. This project does: it builds a small retrieval-augmented generation (RAG) pipeline over a research paper and measures it against 30 hand-labelled questions, then evaluates the generated answers for citation validity and abstention.

Everything runs locally with free tools — no paid APIs, no hosting. Built and measured on an 8GB laptop.

![RAG Evaluation Lab app: cited answer with retrieved chunks](docs/app.png)

## How it works

1. **Extract** — `pypdf` pulls text page by page from *Attention Is All You Need*, keeping page numbers for citations.
2. **Chunk** — each page is split into pieces (character chunks with overlap, or sentence-aware chunks), each tagged with its page.
3. **Retrieve** — hybrid search: dense embeddings (`all-MiniLM-L6-v2` + FAISS) and BM25 keyword search, fused with Reciprocal Rank Fusion.
4. **Generate** — a local LLM (`qwen2.5:1.5b` via Ollama, temperature 0) answers only from the retrieved chunks, cites pages like `[p. 8]`, and abstains with "I don't know based on the document." when the answer is not in the context.
5. **Evaluate** — retrieval is scored with Recall@3 and MRR on 30 labelled questions; generation is scored on citation presence, citation validity, abstention, and manual correctness.

The app is a FastAPI backend (`api.py`) with a React frontend that shows the answer, the retrieved chunks behind it, and an evaluation dashboard.

## Results

### Chunk size (dense retrieval, 30 questions)

| Chunk size | Chunks | Recall@3 | MRR |
|---|---|---|---|
| 300 chars | 164 | 0.87 | 0.850 |
| 600 chars | 85 | 0.87 | 0.772 |
| 1000 chars | 52 | 0.90 | 0.767 |

Bigger chunks find slightly more answers in the top 3; smaller chunks rank the found answers higher.

### Retrieval method (300-char chunks, 30 questions)

| Method | Recall@3 | MRR |
|---|---|---|
| Dense (MiniLM + FAISS) | 0.87 | 0.850 |
| BM25 (keyword) | 0.90 | 0.806 |
| **Hybrid (Reciprocal Rank Fusion)** | **0.93** | **0.861** |

BM25 alone beat dense retrieval on recall — exact technical terms matter in a paper like this. Hybrid was best on both metrics.

### Sentence-aware chunking (max 300 chars, no overlap, 165 chunks)

| Method | Recall@3 | MRR |
|---|---|---|
| Dense | 0.93 | 0.822 |
| BM25 | 0.87 | 0.783 |
| Hybrid | 0.93 | 0.861 |

Sentence-aware chunks helped dense recall but hurt BM25 (no overlap means boundary terms live in only one chunk). Hybrid scored identically under both chunking strategies, so the app uses sentence-aware chunks for cleaner citations.

### Generation (qwen2.5:1.5b, hybrid retrieval, 30 answerable + 5 unanswerable questions)

| Metric | Result |
|---|---|
| Citation present | 27/30 |
| Citation points to a retrieved page | 27/30 |
| Abstained on answerable (bad) | 2/30 |
| Abstained on unanswerable (good) | 5/5 |
| Fully correct (manual judgement) | 18/30 |
| Partially correct | 7/30 |
| Wrong | 3/30 |

## Findings

- **Hybrid retrieval wins.** Dense embeddings miss exact terms; BM25 misses paraphrases. Reciprocal Rank Fusion gets both, and was robust to the chunking strategy.
- **Prompt examples get copied.** The first generation run produced 3 citations to `[p. 3]` — a page never retrieved. The prompt's format example said "cite like `[p. 3]`", and the model copied the number. Changing the example to `[p. N]` eliminated invalid citations (24/30 → 27/30 valid).
- **Tables break sentence-aware chunking.** The ablation table on page 9 has no sentence-ending periods, so it became one 627-char chunk. Both parameter questions ("how many parameters…") abstained: one retrieved the table chunk but the 1.5B model could not parse the number soup; the other never retrieved page 9 at all. Real RAG systems handle tables specially — this is the clearest next improvement.
- **Citation validity is not groundedness.** One answer cited a retrieved page while the actual source page was never retrieved. Checking that a citation points at a retrieved chunk is necessary but not sufficient.
- **A 1.5B model extracts better than it explains.** Numeric facts with clean sentence context were nearly perfect; conceptual "why/how" questions got vague paraphrases. It would rather abstain than hallucinate, which is the right bias for document Q&A.

## Limitations

- One document, 30 questions. Results show how the pipeline behaves on this paper, not in general.
- Labels are page-level, not answer-span level, so a retrieved chunk from the right page can still miss the exact fact.
- Two parameter-question labels were corrected from page 8 to page 9 after the initial retrieval scoring; rerunning retrieval evaluation with the corrected labels is pending.
- Answer correctness was judged manually; there is no automatic faithfulness metric yet.
- Generation quality is bounded by a 1.5B local model chosen to fit in 8GB RAM.

## Run it

You need Python 3.13, Node.js, and [Ollama](https://ollama.com) with the model pulled:

```powershell
ollama pull qwen2.5:1.5b
```

Download the paper (not included in this repo):

```powershell
mkdir data
Invoke-WebRequest -Uri "https://arxiv.org/pdf/1706.03762v7" -OutFile "data\attention.pdf"
```

Install Python dependencies (CPU-only PyTorch first, to avoid the multi-GB GPU build):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Run the evaluations:

```powershell
python eval.py        # chunk-size sweep
python bm25_eval.py   # dense vs BM25 vs hybrid
python gen_eval.py    # generation: citations + abstention (needs Ollama running)
python -m pytest -q   # tests
```

Run the app — backend in one terminal:

```powershell
uvicorn api:app --reload
```

Frontend in a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Then open http://localhost:5173 — ask a question, see the cited answer, the retrieved chunks, and the evaluation dashboard.

## Roadmap

- [x] Retrieval only: chunk, embed, FAISS search with page citations
- [x] Retrieval evaluation: Recall@3 / MRR, chunk-size sweep
- [x] BM25 vs dense vs hybrid comparison
- [x] Sentence-aware chunking experiment
- [x] Local LLM generation with citations and abstention
- [x] Generation evaluation: citation validity, abstention, manual correctness
- [x] FastAPI + React app with retrieved chunks and eval dashboard
- [x] Tests and CI (pytest + frontend build on GitHub Actions)
- [ ] Rerun retrieval evaluation with corrected parameter labels
- [ ] Table-aware chunking
- [ ] Compare a 3B local model on the same generation evaluation
- [ ] Second document, to check the results are not single-paper luck
