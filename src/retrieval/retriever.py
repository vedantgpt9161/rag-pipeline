"""
Retrieval module: similarity search + optional cross-encoder reranking.
"""

from typing import List, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from loguru import logger


class HybridRetriever:
    """
    Retrieves relevant chunks using vector similarity, then reranks
    using a cross-encoder model for higher precision.
    """

    def __init__(
        self,
        vectorstore: Chroma,
        top_k: int = 5,
        fetch_k: int = 20,
        use_reranker: bool = True,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.vectorstore = vectorstore
        self.top_k = top_k
        self.fetch_k = fetch_k
        self.use_reranker = use_reranker
        self.reranker = None

        if use_reranker:
            try:
                from sentence_transformers import CrossEncoder
                self.reranker = CrossEncoder(reranker_model)
                logger.info(f"Reranker loaded: {reranker_model}")
            except ImportError:
                logger.warning("sentence-transformers not found. Reranking disabled.")
                self.use_reranker = False

    def retrieve(self, query: str) -> List[Document]:
        """Retrieve and optionally rerank documents for a query."""
        # Step 1: Vector similarity retrieval (fetch more than needed)
        initial_docs = self.vectorstore.similarity_search(
            query, k=self.fetch_k if self.use_reranker else self.top_k
        )
        logger.debug(f"Retrieved {len(initial_docs)} docs from vector store")

        if not initial_docs:
            return []

        # Step 2: Rerank using cross-encoder
        if self.use_reranker and self.reranker and len(initial_docs) > self.top_k:
            pairs = [(query, doc.page_content) for doc in initial_docs]
            scores = self.reranker.predict(pairs)
            scored_docs = sorted(
                zip(scores, initial_docs), key=lambda x: x[0], reverse=True
            )
            reranked = [doc for _, doc in scored_docs[: self.top_k]]
            logger.debug(f"Reranked to top {self.top_k} docs")
            return reranked

        return initial_docs[: self.top_k]

    def retrieve_with_scores(self, query: str) -> List[Tuple[Document, float]]:
        """Retrieve documents with similarity scores."""
        results = self.vectorstore.similarity_search_with_relevance_scores(
            query, k=self.top_k
        )
        return results
