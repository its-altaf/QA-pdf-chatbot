import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # --- LLM / Embeddings (Google Gemini) ---
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
    LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-2")
    TEMPERATURE = float(os.getenv("TEMPERATURE", 0.2))

    # --- Fallback Configs ---
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    GROK_API_KEY = os.getenv("GROK_API_KEY", "")
    XAI_API_KEY = os.getenv("XAI_API_KEY", "")
    GROK_MODEL = os.getenv("GROK_MODEL", "grok-2-1212")

    # --- Chunking ---
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1500))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 300))

    # --- Retrieval ---
    RETRIEVER_K = int(os.getenv("RETRIEVER_K", 6))

    # --- Storage ---
    VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", "chroma_db")
    UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploaded_pdfs")