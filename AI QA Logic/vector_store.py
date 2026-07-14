"""
Wraps a Chroma vector database: building it from chunks, persisting it,
reloading it, and exposing a retriever.
"""
import os
import shutil
import time
from typing import List, Optional

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from config import Config


class RateLimitedGoogleGenerativeAIEmbeddings(GoogleGenerativeAIEmbeddings):
    def embed_documents(self, texts: List[str], **kwargs) -> List[List[float]]:
        embeddings = []
        batch_size = kwargs.get("batch_size", 100)
        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
        for batch in batches:
            retries = 10
            delay = 2.0
            while retries > 0:
                try:
                    batch_embeddings = super().embed_documents(batch, **kwargs)
                    embeddings.extend(batch_embeddings)
                    break
                except Exception as e:
                    err_msg = str(e)
                    if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                        retries -= 1
                        if retries == 0:
                            raise e
                        
                        import re
                        match = re.search(r"Please retry in ([\d\.]+)s", err_msg)
                        if match:
                            sleep_time = float(match.group(1)) + 1.5
                        else:
                            sleep_time = delay
                            delay *= 2

                        print(f"[embeddings] Rate limit hit (429). Sleeping for {sleep_time:.2f}s before retry... (Retries left: {retries})")
                        time.sleep(sleep_time)
                    else:
                        raise e
        return embeddings

    def embed_query(self, text: str, **kwargs) -> List[float]:
        retries = 10
        delay = 2.0
        while retries > 0:
            try:
                return super().embed_query(text, **kwargs)
            except Exception as e:
                err_msg = str(e)
                if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                    retries -= 1
                    if retries == 0:
                        raise e
                    
                    import re
                    match = re.search(r"Please retry in ([\d\.]+)s", err_msg)
                    if match:
                        sleep_time = float(match.group(1)) + 1.5
                    else:
                        sleep_time = delay
                        delay *= 2

                    print(f"[embeddings] Rate limit hit (429) on query. Sleeping for {sleep_time:.2f}s before retry... (Retries left: {retries})")
                    time.sleep(sleep_time)
                else:
                    raise e


class VectorStoreManager:
    def __init__(self):
        self._embeddings = None
        self.persist_dir = Config.VECTOR_DB_DIR
        self.vectordb: Optional[Chroma] = None

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = RateLimitedGoogleGenerativeAIEmbeddings(
                model=Config.EMBEDDING_MODEL,
                google_api_key=Config.GOOGLE_API_KEY,
            )
        return self._embeddings

    def build(self, chunks: List[Document]) -> Chroma:
        """Create a fresh vector store from document chunks (overwrites any existing one)."""
        if self.vectordb is not None:
            try:
                self.vectordb._client.close()
            except Exception as e:
                print(f"[vector_store] Error closing Chroma client: {e}")
            self.vectordb = None

        import gc
        gc.collect()

        import time
        if os.path.exists(self.persist_dir):
            for i in range(5):
                try:
                    shutil.rmtree(self.persist_dir)
                    break
                except PermissionError:
                    time.sleep(0.5)
            else:
                shutil.rmtree(self.persist_dir, ignore_errors=True)

        # Batch insertion into Chroma to prevent SQLite operational limits on Windows
        batch_size = 100
        first_batch = chunks[:batch_size]
        self.vectordb = Chroma.from_documents(
            documents=first_batch,
            embedding=self.embeddings,
            persist_directory=self.persist_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )
        
        remaining = chunks[batch_size:]
        if remaining:
            for i in range(0, len(remaining), batch_size):
                sub_batch = remaining[i : i + batch_size]
                self.vectordb.add_documents(sub_batch)
                
        return self.vectordb

    def add_documents(self, chunks: List[Document]) -> Chroma:
        """Add more chunks to an existing (or new) vector store."""
        if self.vectordb is None:
            return self.build(chunks)
        
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            sub_batch = chunks[i : i + batch_size]
            self.vectordb.add_documents(sub_batch)
        return self.vectordb

    def load_existing(self) -> Optional[Chroma]:
        """Reload a previously persisted vector store from disk, if present."""
        if os.path.exists(self.persist_dir):
            if self.vectordb is not None:
                try:
                    self.vectordb._client.close()
                except Exception:
                    pass
            self.vectordb = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embeddings,
                collection_metadata={"hnsw:space": "cosine"},
            )
        return self.vectordb

    def get_retriever(self, k: Optional[int] = None):
        if self.vectordb is None:
            raise ValueError("Vector store not initialized. Call build() or load_existing() first.")
        return self.vectordb.as_retriever(search_kwargs={"k": k or Config.RETRIEVER_K})