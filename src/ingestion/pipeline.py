"""
Document ingestion pipeline.
Loads documents → chunks → embeds → stores in ChromaDB.
"""

import os
from pathlib import Path
from typing import List, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredHTMLLoader,
)
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from loguru import logger
from tqdm import tqdm


class DocumentIngestionPipeline:
    """
    Ingests documents from a directory, chunks them, and stores
    embeddings in ChromaDB.
    """

    LOADER_MAP = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".html": UnstructuredHTMLLoader,
    }

    def __init__(
        self,
        persist_dir: str = "./data/chroma_db",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        collection_name: str = "rag_documents",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        logger.info(f"Loading embedding model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ".", " ", ""],
        )

        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_dir,
        )
        logger.info("Vector store initialized")

    def load_documents(self, data_dir: str) -> List[Document]:
        """Load all supported documents from a directory."""
        data_path = Path(data_dir)
        if not data_path.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        docs = []
        supported = list(self.LOADER_MAP.keys())

        for ext, loader_cls in self.LOADER_MAP.items():
            files = list(data_path.glob(f"**/*{ext}"))
            if not files:
                continue
            logger.info(f"Found {len(files)} {ext} file(s)")
            for fpath in tqdm(files, desc=f"Loading {ext}"):
                try:
                    loader = loader_cls(str(fpath))
                    file_docs = loader.load()
                    for doc in file_docs:
                        doc.metadata["source_file"] = fpath.name
                        doc.metadata["file_type"] = ext
                    docs.extend(file_docs)
                except Exception as e:
                    logger.warning(f"Failed to load {fpath.name}: {e}")

        logger.info(f"Total documents loaded: {len(docs)}")
        return docs

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into overlapping chunks."""
        chunks = self.text_splitter.split_documents(documents)
        logger.info(f"Created {len(chunks)} chunks from {len(documents)} documents")
        return chunks

    def ingest(self, data_dir: str) -> dict:
        """Full ingestion pipeline: load → chunk → embed → store."""
        logger.info(f"Starting ingestion from: {data_dir}")

        docs = self.load_documents(data_dir)
        if not docs:
            return {"status": "error", "message": "No documents found"}

        chunks = self.chunk_documents(docs)

        logger.info("Adding chunks to vector store...")
        batch_size = 100
        for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
            batch = chunks[i : i + batch_size]
            self.vectorstore.add_documents(batch)

        collection_count = self.vectorstore._collection.count()
        logger.success(f"Ingestion complete. Vector store has {collection_count} chunks.")

        return {
            "status": "success",
            "documents_loaded": len(docs),
            "chunks_created": len(chunks),
            "total_in_store": collection_count,
        }

    def get_vectorstore(self) -> Chroma:
        return self.vectorstore


if __name__ == "__main__":
    pipeline = DocumentIngestionPipeline()
    result = pipeline.ingest("./data/sample_docs")
    print(result)
