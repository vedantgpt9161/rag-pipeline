"""
FastAPI application exposing the RAG pipeline as a REST API.

Endpoints:
  POST /query        - Ask a question
  POST /ingest       - Upload and ingest documents
  GET  /health       - Health check with component status
  GET  /stats        - Vector store statistics
  POST /evaluate     - Run RAGAS evaluation on test set
"""

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel

load_dotenv()


# ── Pydantic Models ───────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "question": "What are the main benefits of RAG over fine-tuning?",
                "session_id": "user-123",
            }
        }


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[dict]
    num_sources: int
    latency_ms: float
    session_id: Optional[str]


class EvalRequest(BaseModel):
    questions: List[str]
    ground_truths: Optional[List[str]] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    components: dict


# ── App Lifecycle ─────────────────────────────────────────────────────────────

rag_chain = None
ingestion_pipeline = None
evaluator = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize pipeline components on startup."""
    global rag_chain, ingestion_pipeline, evaluator

    logger.info("Starting RAG Pipeline API...")

    try:
        from src.ingestion.pipeline import DocumentIngestionPipeline
        from src.retrieval.retriever import HybridRetriever
        from src.generation.rag_chain import RAGChain
        from src.evaluation.ragas_eval import RAGEvaluator

        ingestion_pipeline = DocumentIngestionPipeline(
            persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            chunk_size=int(os.getenv("CHUNK_SIZE", 1000)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 200)),
        )

        retriever = HybridRetriever(
            vectorstore=ingestion_pipeline.get_vectorstore(),
            top_k=int(os.getenv("TOP_K_RETRIEVAL", 5)),
            use_reranker=True,
        )

        rag_chain = RAGChain(
            retriever=retriever,
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        )

        evaluator = RAGEvaluator()
        logger.success("All components initialized successfully")

    except Exception as e:
        logger.error(f"Startup error: {e}")

    yield

    logger.info("Shutting down RAG Pipeline API")


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Production RAG Pipeline",
    description="End-to-end RAG system with RAGAS evaluation suite",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Infrastructure"])
async def health_check():
    """Returns health status of all pipeline components."""
    try:
        doc_count = ingestion_pipeline.vectorstore._collection.count() if ingestion_pipeline else 0
        return HealthResponse(
            status="healthy",
            version="1.0.0",
            components={
                "vector_store": "ok" if ingestion_pipeline else "not initialized",
                "rag_chain": "ok" if rag_chain else "not initialized",
                "evaluator": "ok" if evaluator else "not initialized",
                "documents_indexed": doc_count,
            },
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query(request: QueryRequest):
    """
    Query the RAG pipeline with a natural language question.
    Returns answer with cited sources.
    """
    if not rag_chain:
        raise HTTPException(status_code=503, detail="RAG chain not initialized")

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    session_id = request.session_id or str(uuid.uuid4())

    start = time.time()
    result = rag_chain.query(request.question, session_id=session_id)
    latency_ms = round((time.time() - start) * 1000, 2)

    logger.info(f"Query answered in {latency_ms}ms | session={session_id}")

    return QueryResponse(
        **result,
        latency_ms=latency_ms,
        session_id=session_id,
    )


@app.post("/ingest", tags=["Data Management"])
async def ingest_documents(files: List[UploadFile] = File(...)):
    """Upload and ingest documents (PDF, TXT, HTML) into the vector store."""
    if not ingestion_pipeline:
        raise HTTPException(status_code=503, detail="Ingestion pipeline not ready")

    upload_dir = Path("./data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for file in files:
        ext = Path(file.filename).suffix.lower()
        if ext not in [".pdf", ".txt", ".html"]:
            continue
        dest = upload_dir / file.filename
        dest.write_bytes(await file.read())
        saved.append(str(dest))

    if not saved:
        raise HTTPException(status_code=400, detail="No supported files uploaded (pdf/txt/html)")

    result = ingestion_pipeline.ingest(str(upload_dir))
    return {"uploaded_files": len(saved), "ingestion_result": result}


@app.get("/stats", tags=["Data Management"])
async def get_stats():
    """Returns vector store statistics."""
    if not ingestion_pipeline:
        raise HTTPException(status_code=503, detail="Not initialized")
    count = ingestion_pipeline.vectorstore._collection.count()
    return {"total_chunks_indexed": count, "collection": ingestion_pipeline.collection_name}


@app.post("/evaluate", tags=["Evaluation"])
async def run_evaluation(request: EvalRequest):
    """
    Run RAGAS evaluation on a set of test questions.
    Returns faithfulness, answer_relevancy, context_precision scores.
    """
    if not evaluator or not rag_chain:
        raise HTTPException(status_code=503, detail="Evaluator or RAG chain not initialized")

    if len(request.questions) == 0:
        raise HTTPException(status_code=400, detail="Provide at least one test question")

    summary = evaluator.evaluate(
        rag_chain=rag_chain,
        test_questions=request.questions,
        ground_truths=request.ground_truths,
    )
    return {"evaluation_summary": summary}
