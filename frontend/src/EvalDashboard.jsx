const retrieval = [
    { method: "Dense (MiniLM + FAISS)", recall: "0.87", mrr: "0.850" },
    { method: "BM25 (keyword)", recall: "0.90", mrr: "0.806" },
    { method: "Hybrid (RRF)", recall: "0.93", mrr: "0.861" },
];

const generation = [
    { metric: "Citation present", result: "27/30" },
    { metric: "Citation points to a retrieved page", result: "27/30" },
    { metric: "Abstained on answerable (bad)", result: "2/30" },
    { metric: "Abstained on unanswerable (good)", result: "5/5" },
    { metric: "Fully correct (manual judgement)", result: "18/30" },
    { metric: "Partially correct", result: "7/30" },
    { metric: "Wrong", result: "3/30" },
];

function EvalDashboard() {
    return (
        <section className="dashboard">
            <h2>Evaluation results</h2>
            <p className="subtitle">
                30 hand-labelled questions over the paper; generation with
                qwen2.5:1.5b running locally via Ollama.
            </p>

            <h3>Retrieval (300-char chunks)</h3>
            <table>
                <thead>
                    <tr><th>Method</th><th>Recall@3</th><th>MRR</th></tr>
                </thead>
                <tbody>
                    {retrieval.map((r) => (
                        <tr key={r.method}>
                            <td>{r.method}</td><td>{r.recall}</td><td>{r.mrr}</td>
                        </tr>
                    ))}
                </tbody>
            </table>

            <h3>Generation</h3>
            <table>
                <thead>
                    <tr><th>Metric</th><th>Result</th></tr>
                </thead>
                <tbody>
                    {generation.map((g) => (
                        <tr key={g.metric}>
                            <td>{g.metric}</td><td>{g.result}</td>
                        </tr>
                    ))}
                </tbody>
            </table>
        </section>
    );
}

export default EvalDashboard;