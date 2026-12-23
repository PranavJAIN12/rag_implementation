# Insurellm RAG (Retrieval-Augmented Generation) Assistant

Local Retrieval-Augmented Generation assistant built with **Ollama**, **ChromaDB**, and **Gradio** for knowledge base retrieval and question answering.

## Features

- **Retrieval-Augmented Generation (RAG)** — Answers questions grounded in local Markdown documents
- **Query Rewriting** — Reformulates user questions for improved retrieval recall
- **Reranking** — Reorders retrieved chunks by relevance using the local LLM
- **Vector Storage** — Persists embeddings in ChromaDB for semantic search
- **Gradio Interface** — Web UI displaying responses alongside retrieved source chunks
- **Local Execution** — Runs locally through Ollama with no paid API requirement
- **Evaluation Harness** — CLI script measuring retrieval and abstention metrics against a grounded JSONL dataset

## Prerequisites

- **Python 3.9+**
- **Ollama** running locally (`http://localhost:11434`)
- **Models:** `llama3.2` and `nomic-embed-text`

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/PranavJAIN12/rag_implementation.git
   cd rag_implementation
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env if needed (defaults target local Ollama)
   ```

5. **Ingest the knowledge base**
   ```bash
   python main.py --ingest
   # or directly:
   python pro_implementation/ingest.py
   ```

## Quick Start

Start the Gradio interface:

```bash
python main.py
```

The application opens at `http://localhost:7860`.

## Project Structure

```text
rag_implementation/
├── main.py                    # Main launcher
├── requirements.txt           # Python dependencies
├── README.md                  # Documentation
├── .env.example               # Environment template
├── .gitignore                 # Git ignore rules
├── eval/
│   ├── evaluate_rag.py        # Evaluation CLI (Hit@K, MRR, fact recall, abstention)
│   └── test_cases.jsonl       # Grounded evaluation dataset
├── pro_implementation/
│   ├── answer.py              # RAG pipeline and Gradio UI
│   ├── ingest.py              # Document ingestion pipeline
│   └── app.py                 # Additional app logic
├── knowledge_base/
│   └── data/
│       ├── space_exploration.md
│       └── lost_library.md
└── preprocessed_db/           # Generated vector DB (ignored by git)
```

## How It Works

### Ingestion Pipeline (`pro_implementation/ingest.py`)
1. Loads Markdown files from `knowledge_base/data/`
2. Splits documents with `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=100` characters)
3. Generates embeddings using `nomic-embed-text`
4. Stores vectors and metadata in ChromaDB

### Query Pipeline (`pro_implementation/answer.py`)
1. **Query Rewriting** — Reformulates the question using recent conversation context
2. **Vector Search** — Retrieves top `RETRIEVAL_K` chunks for both original and rewritten queries
3. **Merge & Rerank** — Deduplicates chunks and orders them by relevance via the local LLM
4. **Generation** — Answers strictly from the retrieved context or returns the abstention message

## Evaluation

A zero-extra-dependency evaluation harness lives in `eval/`:

- `eval/test_cases.jsonl` — 8 test cases derived from `knowledge_base/data/` (6 factual/multi-fact and 2 out-of-scope abstention checks)
- `eval/evaluate_rag.py` — computes **Retrieval Hit@K**, **MRR**, **keyword fact recall**, **abstention rate**, and per-query latency against your local Ollama and ChromaDB setup

```bash
# Validate dataset without running Ollama or ChromaDB
python eval/evaluate_rag.py --dry-run

# Evaluate retrieval only (requires ingested ChromaDB + Ollama embeddings)
python eval/evaluate_rag.py --retrieval-only

# Full end-to-end evaluation with JSON report output
python eval/evaluate_rag.py --output eval/latest_report.json
```

Scores depend on the local Ollama model and ingested vector database, so no pre-recorded metrics are checked in.

## Configuration

Edit constants in `pro_implementation/answer.py`:

```python
MODEL = "llama3.2"
OLLAMA_BASE_URL = "http://localhost:11434"
RETRIEVAL_K = 3
FINAL_K = 3
embedding_model = "nomic-embed-text"
```

## Adding Knowledge Base Documents

1. Add `.md` files under `knowledge_base/data/`
2. Re-run ingestion:
   ```bash
   python pro_implementation/ingest.py
   ```
3. Restart the application to query the updated index.

## Troubleshooting

- **Connection refused:** Confirm Ollama is running (`ollama serve`).
- **Missing models:** Pull required models with `ollama pull llama3.2` and `ollama pull nomic-embed-text`.
- **Slow responses:** Reduce `RETRIEVAL_K` and `FINAL_K` in `answer.py` or adjust chunk size in `ingest.py`.

## Dependencies

Key packages listed in `requirements.txt`:

- `openai` — OpenAI-compatible client targeting local Ollama
- `chromadb` — Local vector database
- `langchain` — Text splitting utilities
- `litellm` — LLM integration
- `gradio` — Web UI
- `pydantic` — Structured validation
- `python-dotenv` — Environment configuration

## License

For educational and portfolio purposes.

## Contributing

Issues and pull requests are welcome for additional knowledge base documents, prompt improvements, or evaluation test cases.
