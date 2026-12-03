# ResearchMind AI v3.0

Local multi-agent research report generator (Ollama + DuckDuckGo + Streamlit).

## Setup
    pip install -r requirements.txt
    ollama pull llama3.2:1b
    ollama pull llama3.2:3b          # optional, better quality
    ollama pull nomic-embed-text     # embeddings for semantic retrieval
    streamlit run app.py

For faster parallel writing start Ollama with: OLLAMA_NUM_PARALLEL=3 ollama serve

## Files
- app.py            Streamlit UI (Generate, Model Comparison, Experiments, Dataset, Architecture)
- multi_agent.py    Researcher, Planner, Retriever, Writer, Verifier, Editor + Orchestrator
- tools.py          Search, scraping, credibility scoring, hybrid retrieval
- verification.py   Evidence extraction, sentence verification, metrics
- experiments.py    Model comparison and ablation study
- dataset.py        Run logging and dataset creation (data/*.csv, data/runs.jsonl)
- report_builder.py Word export (landscape, two columns, references with links)
- agents.py, pipeline.py, config.py
