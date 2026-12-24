import { useState } from "react";
import "./App.css";
import EvalDashboard from "./EvalDashboard";

function App() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function ask(e) {
    e.preventDefault();
    if (!question.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const res = await fetch("http://127.0.0.1:8000/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      if (!res.ok) throw new Error(`Server returned ${res.status}`);
      setResult(await res.json());
    } catch (err) {
      setError("Could not reach the backend. Is uvicorn still running?");
    } finally {
      setLoading(false);
    }
  }

  return (

    <main className="app">
      <h1>RAG Evaluation Lab</h1>
      <p className="subtitle">
        Ask questions about “Attention Is All You Need”. Answers come only
        from the paper, with page citations — or an honest “I don't know”.
      </p>

      <form onSubmit={ask} className="ask-form">
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="What BLEU score did the model achieve on English to German translation?"
        />
        <button type="submit" disabled={loading}>
          {loading ? "Thinking…" : "Ask"}
        </button>
      </form>

      {error && <p className="error">{error}</p>}

      {result && (
        <section className="result">
          <p className="answer">{result.answer}</p>
          <p className="pages">
            <h3>Retrieved chunks</h3>
            {result.chunks.map((c, i) => (
              <div key={i} className="chunk">
                <strong>[p. {c.page}]</strong> {c.text}
              </div>
            ))}
          </p>
        </section>
      )}
      <EvalDashboard />
    </main>
  );
}

export default App;