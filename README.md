# 🔍 Production RAG Pipeline with Evaluation Suite

A production-grade **Retrieval-Augmented Generation (RAG)** system built with LangChain, FastAPI, ChromaDB, and automated RAGAS evaluation. Designed for scalability, observability, and easy deployment.

## 🏗️ Architecture

```
Documents → Chunking → Embedding → ChromaDB
                                        ↓
User Query → FastAPI → Retriever → Reranker → LLM → Response
                                                        ↓
                                              RAGAS Evaluation
```

## ✨ Features

| Feature | Implementation |
|---|---|
| **Document ingestion** | PDF, TXT, HTML via LangChain loaders |
| **Smart chunking** | Recursive character splitter with overlap |
| **Embeddings** | HuggingFace `bge-small-en-v1.5` (free, local) |
| **Vector store** | ChromaDB with persistence |
| **Reranking** | Cross-encoder for precision boost |
| **LLM generation** | OpenAI GPT-4o-mini (configurable) |
| **Observability** | LangSmith tracing for every query |
| **Evaluation** | RAGAS: faithfulness, relevancy, precision, recall |
| **REST API** | FastAPI with Swagger docs at `/docs` |
| **CI/CD** | GitHub Actions with test coverage |
| **Deployment** | Docker + health checks |

## 🚀 Quick Start

### 1. Clone & install
```bash
git clone https://github.com/YOUR_USERNAME/rag-pipeline.git
cd rag-pipeline
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Add your OPENAI_API_KEY and LANGCHAIN_API_KEY
```

### 3. Run demo
```bash
python scripts/run_demo.py
```

### 4. Start API server
```bash
uvicorn src.api.main:app --reload
# Visit http://localhost:8000/docs for Swagger UI
```

### 5. Docker
```bash
docker build -t rag-pipeline .
docker run -p 8000:8000 --env-file .env rag-pipeline
```

## 📡 API Endpoints

```bash
# Health check
curl http://localhost:8000/health

# Query the RAG system
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "session_id": "user-1"}'

# Upload documents
curl -X POST http://localhost:8000/ingest \
  -F "files=@document.pdf"

# Run RAGAS evaluation
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"questions": ["What is RAG?", "What are its benefits?"]}'
```

## 🧪 Evaluation Metrics (RAGAS)

| Metric | What it measures |
|---|---|
| **Faithfulness** | Is the answer grounded in retrieved context? |
| **Answer Relevancy** | Does the answer address the question? |
| **Context Precision** | Are retrieved chunks actually relevant? |
| **Context Recall** | Did retrieval miss any important information? |

## 🗂️ Project Structure

```
rag-pipeline/
├── src/
│   ├── ingestion/      # Document loading, chunking, embedding
│   ├── retrieval/      # Vector search + cross-encoder reranking
│   ├── generation/     # LangChain RAG chain + LangSmith tracing
│   ├── evaluation/     # RAGAS evaluation suite
│   └── api/            # FastAPI application
├── tests/              # pytest integration tests
├── scripts/            # Demo and utility scripts
├── data/               # Sample documents + ChromaDB store
├── .github/workflows/  # CI/CD with GitHub Actions
├── Dockerfile
└── requirements.txt
```

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=src
```

## 📊 Sample Evaluation Output

```json
{
  "metrics": {
    "faithfulness": {"mean": 0.87, "grade": "Excellent"},
    "answer_relevancy": {"mean": 0.91, "grade": "Excellent"},
    "context_precision": {"mean": 0.78, "grade": "Good"}
  }
}
```

## 🛠️ Tech Stack

- **LangChain 0.2** — RAG chain orchestration
- **ChromaDB** — Local vector store with persistence
- **HuggingFace Embeddings** — `bge-small-en-v1.5` (runs locally, no cost)
- **FastAPI** — Production REST API
- **RAGAS** — Automated RAG evaluation framework
- **LangSmith** — Query tracing and observability
- **Docker** — Containerized deployment
- **GitHub Actions** — CI/CD pipeline

## 📄 License

MIT
