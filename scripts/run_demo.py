"""
End-to-end demo script.
Run: python scripts/run_demo.py
"""

import os
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Create sample docs for demo
sample_dir = Path("./data/sample_docs")
sample_dir.mkdir(parents=True, exist_ok=True)

sample_text = """
Retrieval-Augmented Generation (RAG) is an AI architecture that enhances
large language models by retrieving relevant documents from an external
knowledge base before generating a response.

Benefits of RAG over fine-tuning:
1. No expensive retraining — knowledge updates only require re-ingesting docs
2. Source citations — the model can point to exact documents used
3. Reduced hallucination — answers grounded in retrieved context
4. Domain adaptation — works immediately on any document corpus

Architecture components:
- Document Ingestion: Load, chunk, and embed documents into a vector store
- Retrieval: Similarity search to find relevant chunks for a query
- Reranking: Cross-encoder to re-score and filter retrieved chunks
- Generation: LLM uses retrieved context to answer the question
- Evaluation: RAGAS metrics to measure answer quality automatically
"""

(sample_dir / "rag_overview.txt").write_text(sample_text)
print("Sample document created")

# Run ingestion
from src.ingestion.pipeline import DocumentIngestionPipeline
from src.retrieval.retriever import HybridRetriever
from src.generation.rag_chain import RAGChain

print("\n=== Step 1: Ingesting documents ===")
ingestion = DocumentIngestionPipeline()  # Skip reranker for demo speed
result = ingestion.ingest("./data/sample_docs")
print(json.dumps(result, indent=2))

print("\n=== Step 2: Running test queries ===")
retriever = HybridRetriever(vectorstore=ingestion.get_vectorstore(), top_k=3, use_reranker=False)
chain = RAGChain(retriever=retriever)

test_questions = [
    "What are the benefits of RAG over fine-tuning?",
    "What are the main components of a RAG architecture?",
]

for q in test_questions:
    result = chain.query(q)
    print(f"\nQ: {result['question']}")
    print(f"A: {result['answer'][:300]}...")
    print(f"Sources: {result['num_sources']}")

print("\n=== Demo complete! ===")
print("Start API server with: uvicorn src.api.main:app --reload")
