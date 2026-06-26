"""
Generation module: LangChain RAG chain with LangSmith tracing.
"""

import os
from typing import Any, Dict, List, Optional

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from loguru import logger


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a precise and helpful assistant. Answer the user's question 
using ONLY the provided context. If the context does not contain enough information 
to answer confidently, say "I don't have enough information to answer this accurately."

Always cite which part of the context supports your answer.

Context:
{context}""",
        ),
        ("human", "{input}"),
    ]
)


class RAGChain:
    """
    Production RAG chain with:
    - Configurable LLM (OpenAI / Anthropic)
    - LangSmith tracing enabled automatically via env vars
    - Source document tracking
    """

    def __init__(
        self,
        retriever,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        self.retriever_obj = retriever

        logger.info(f"Initializing LLM: {model}")
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # Create LangChain retrieval chain
        question_answer_chain = create_stuff_documents_chain(self.llm, RAG_PROMPT)
        self.chain = create_retrieval_chain(
            retriever.vectorstore.as_retriever(
                search_kwargs={"k": retriever.top_k}
            ),
            question_answer_chain,
        )
        logger.info("RAG chain initialized with LangSmith tracing")

    def query(self, question: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Run a query through the RAG chain.
        Returns answer, source documents, and metadata.
        """
        logger.info(f"Processing query: {question[:80]}...")

        config = {}
        if session_id:
            config["configurable"] = {"session_id": session_id}

        result = self.chain.invoke({"input": question}, config=config)

        sources = [
            {
                "content": doc.page_content[:200] + "...",
                "source": doc.metadata.get("source_file", "unknown"),
                "page": doc.metadata.get("page", "N/A"),
            }
            for doc in result.get("context", [])
        ]

        return {
            "question": question,
            "answer": result["answer"],
            "sources": sources,
            "num_sources": len(sources),
        }
