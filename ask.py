import sys
from retriever import HybridRetriever
from generate import answer_question

retriever = HybridRetriever("data/attention.pdf")
question = " ".join(sys.argv[1:]) or (
    "What BLEU score did the model achieve on English to German translation?"
)
answer, results = answer_question(retriever, question)
print(answer)
print("\n--- retrieved pages:", [c["page"] for c in results])
