import json
import urllib.request


def answer_question(retriever, question, model="qwen2.5:1.5b"):
    results = retriever.search(question, k=3)
    context = "\n\n".join(f"[p. {c['page']}] {c['text']}" for c in results)
    prompt = f"""Answer the question using ONLY the context below.
Rules:
1. Every sentence of your answer MUST end with a citation in exactly
   this format: [p. N]
2. Use the page number shown at the start of the context passage
   you used. Never write "page N" in words.
3. If the context does not contain the answer, reply with exactly:
   I don't know based on the document.
4. Be concise: one or two sentences.

Example of the required format:
The model uses 8 attention heads [p. 5].

Context:
{context}

Question: {question}
Answer:"""
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        answer = json.loads(resp.read())["response"].strip()
    return answer, [c["page"] for c in results]
