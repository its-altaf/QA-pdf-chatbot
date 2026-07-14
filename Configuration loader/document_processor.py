"""
Handles loading documents (PDF, DOCX, CSV) and splitting them into retrieval-friendly chunks.
"""
from typing import List
import os

from langchain_community.document_loaders import PyPDFLoader, CSVLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import Config


class DocumentProcessor:
    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def load_document(self, file_path: str) -> List[Document]:
        """Load a single document using the appropriate loader based on extension."""
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".csv":
            loader = CSVLoader(file_path)
        elif ext in [".docx", ".doc"]:
            loader = Docx2txtLoader(file_path)
        else:
            raise ValueError(f"Unsupported file extension: {ext}")
            
        return loader.load()

    def load_documents(self, file_paths: List[str]) -> List[Document]:
        """Load multiple documents, skipping any that fail to parse."""
        docs: List[Document] = []
        for path in file_paths:
            try:
                docs.extend(self.load_document(path))
            except Exception as exc:  # noqa: BLE001
                print(f"[document_processor] Failed to load {path}: {exc}")
        return docs

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split page-level documents into smaller overlapping chunks."""
        chunks = self.splitter.split_documents(documents)
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
        return chunks

    def process(self, file_paths: List[str]) -> List[Document]:
        """Full pipeline: load documents -> split into chunks."""
        raw_docs = self.load_documents(file_paths)
        return self.split_documents(raw_docs)
