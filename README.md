# DocuMind — PDF QA Bot (LangChain + Gradio)

A retrieval-augmented question-answering assistant over a library of PDF
documents, built with LangChain, an OpenAI LLM, Chroma as the vector store,
and a modern Gradio UI.

## Architecture / workflow

```
 PDF files
    │
    ▼
 [1] Document Loader (PyPDFLoader)        → one Document per page
    │
    ▼
 [2] Text Splitter (RecursiveCharacterTextSplitter)
    │                                       → overlapping ~1000-char chunks
    ▼
 [3] Embedding Model (OpenAI text-embedding-3-small)
    │                                       → chunk vectors
    ▼
 [4] Vector Database (Chroma, persisted to disk)
    │
    ▼
 [5] Retriever (top-k similarity search, history-aware rewriting)
    │
    ▼
 [6] LLM (gpt-4o-mini) + "stuff documents" chain → grounded answer + sources
    │
    ▼
 [7] Gradio UI → chat + upload panel
```

## File layout

| File                     | Responsibility                                             |
|--------------------------|--------------------------------------------------------------|
| `config.py`              | All tunables, loaded from `.env`                            |
| `document_processor.py`  | Load PDFs, split into chunks                                 |
| `vector_store.py`        | Build / persist / reload the Chroma vector DB, expose retriever |
| `qa_engine.py`           | History-aware retrieval chain + answer generation            |
| `app.py`                 | Gradio front-end wiring everything together                  |


