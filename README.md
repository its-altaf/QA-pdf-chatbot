# DocuMind — PDF QA Bot (LangChain + Gradio)
A retrieval-augmented question-answering assistant over a library of PDF documents, built with a production-grade RAG pipeline featuring a multi-provider fallback mechanism, local persistence, and an interactive Gradio interface.

## Problem Statement
Manually reading and searching for specific information in large volumes of PDFs is tedious and inefficient. This project solves this by constructing a Retrieval-Augmented Generation (RAG) system that automatically digests uploaded documents, chunks them semantically, indexes them in a local vector database, and answers user queries in natural language with precise source references (filename and page number).

## Key Features
* **Modular architecture** — clean separation of duties across distinct folders (ingestion, processing, vector storage, engine, and frontend UI) for maximum maintainability.
* **Robust Fallback Rotation** — automated failover mechanism that transitions dynamically from Google Gemini (primary) to OpenAI, and then to Groq / Grok (xAI) when rate limits or API quotas are exceeded, ensuring zero downtime.
* **Semantic Chunking & Embedding** — leverages `RecursiveCharacterTextSplitter` and advanced embedding models to generate overlapping context chunks.
* **Persisted Vector Database** — incorporates a persistent Chroma DB directory on disk, bypassing the need to re-index documents on restart.
* **History-Aware Conversations** — employs a context-preserving query rewriting sub-chain that reformulates follow-up user queries before scanning the vector database.
* **Interactive UI** — modern Gradio dashboard featuring side-by-side file uploading status and a responsive chat interface.
* **Containerization** — includes a production-ready `Dockerfile` for seamless deployment across target cloud providers.

## Tech Stack
Python LangChain ChromaDB Gradio PyPDF Docker Google-Gemini OpenAI Groq Grok python-dotenv

## Project Structure
* `app.py` — Flask-like Gradio front-end interface and system coordinator
* `config.py` — centralized configuration and environment manager
* `AI QA Logic/` — folder containing `vector_store.py` (Chroma database setup, collection reloading, and retriever configuration)
* `Configuration loader/` — folder containing `document_processor.py` (PDF extraction and text chunking logic)
* `PDF processing script/` — folder containing `qa_engine.py` (LLM setup, fallback chaining, history-condensing, and RAG execution)
* `Dockerfile` — container image configuration instructions
* `.gitignore` & `.dockerignore` — excludes credentials, virtual environments, and local data files from Git / Docker contexts
* `env.example` — environment variables template for onboarding developers
* `requirements.txt` — Python dependencies specification

## Workflow
PDF Upload & Ingestion → 2. Semantic Chunking (Recursive Splitter) → 3. Vector Embedding & Persisting (Chroma DB) → 4. History-Aware Query Condensing → 5. Retrieval & RAG Answer Generation (with LLM Fallback rotation) → 6. Source Attribution & UI Display
