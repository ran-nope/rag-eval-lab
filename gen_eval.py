import json
import re
from retriever import HybridRetriever
from generate import answer_question

UNANSWERABLE = [
    "What is the capital of France?",
    "Who won the FIFA World Cup in 2018?",
    "What is the boiling point of water?",
    "How many moons does Jupiter have?",
    "What year was the Eiffel Tower built?",
]

retriever = HybridRetriever("data/attention.pdf")
with open("questions.json") as f:
    questions = json.load(f)

rows = []
for item in questions:
    answer, results = answer_question(retriever, item["question"])
    pages = [c["page"] for c in results]
    cited = [int(p) for p in re.findall(r"\[p\. (\d+)\]", answer)]
    rows.append({
        "question": item["question"],
        "expected_pages": item["pages"],
        "retrieved_pages": pages,
        "answer": answer,
        "cited_pages": cited,
        "abstained": answer.startswith("I don't know"),
    })
    print(
        f"Q: {item['question']}\nA: {answer}\n   retrieved {pages} cited {cited}\n")

for q in UNANSWERABLE:
    answer, results = answer_question(retriever, q)
    pages = [c["page"] for c in results]
    rows.append({
        "question": q,
        "expected_pages": [],
        "retrieved_pages": pages,
        "answer": answer,
        "cited_pages": [],
        "abstained": answer.startswith("I don't know"),
    })
    print(f"Q: {q}\nA: {answer}\n")

answerable = rows[:len(questions)]
unanswerable = rows[len(questions):]
with_citation = sum(1 for r in answerable if r["cited_pages"])
valid_citation = sum(
    1 for r in answerable
    if r["cited_pages"]
    and all(p in r["retrieved_pages"] for p in r["cited_pages"])
)
print(f"citation present: {with_citation}/{len(answerable)}")
print(
    f"citation points to a retrieved page: {valid_citation}/{len(answerable)}")
print(f"abstained on answerable (bad): "
      f"{sum(r['abstained'] for r in answerable)}/{len(answerable)}")
print(f"abstained on unanswerable (good): "
      f"{sum(r['abstained'] for r in unanswerable)}/{len(unanswerable)}")

with open("gen_results.json", "w") as f:
    json.dump(rows, f, indent=2)
