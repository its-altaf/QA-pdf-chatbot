import os
import sys

# Add custom directories to system path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "AI QA Logic"))
sys.path.append(os.path.join(current_dir, "Configuration loader"))
sys.path.append(os.path.join(current_dir, "PDF processing script"))

import gradio as gr
from langchain_core.messages import HumanMessage, AIMessage

from config import Config
from document_processor import DocumentProcessor
from vector_store import VectorStoreManager
from qa_engine import QAEngine

os.makedirs(Config.UPLOAD_DIR, exist_ok=True)

processor = DocumentProcessor()
vs_manager = VectorStoreManager()
qa_engine: QAEngine | None = None


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
def process_files(files, progress=gr.Progress()):
    global qa_engine

    if not files:
        return "⚠️ Please upload at least one document.", gr.update(interactive=False)
    if not Config.GOOGLE_API_KEY:
        return (
            "⚠️ No GOOGLE_API_KEY found. Add it to a .env file (see .env.example) and restart.",
            gr.update(interactive=False),
        )

    progress(0.1, desc="Reading document pages...")
    file_paths = [f.name for f in files]
    chunks = processor.process(file_paths)

    if not chunks:
        return "⚠️ Couldn't extract any text from the uploaded file(s).", gr.update(interactive=False)

    progress(0.5, desc="Embedding chunks and building vector index...")
    vs_manager.build(chunks)
    retriever = vs_manager.get_retriever()

    progress(0.85, desc="Initializing QA engine...")
    qa_engine = QAEngine(retriever)

    progress(1.0, desc="Done")
    status = (
        f"✅ Indexed {len(files)} document(s) into {len(chunks)} chunks. "
        f"Ask away in the chat panel."
    )
    return status, gr.update(interactive=True, placeholder="Ask something about your documents...")


def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                if "text" in item:
                    texts.append(item["text"])
                elif "content" in item:
                    texts.append(item["content"])
        return " ".join(texts)
    if isinstance(content, dict):
        if "text" in content:
            return content["text"]
        if "content" in content:
            return content["content"]
    return str(content) if content is not None else ""


def user_message(user_msg, history):
    if not user_msg.strip():
        return "", history
    return "", history + [{"role": "user", "content": user_msg}]


def respond(history):
    global qa_engine

    if not history:
        return history

    # Sanitize history to convert any legacy tuple/list formats to the dictionary format
    sanitized_history = []
    for msg in history:
        if isinstance(msg, (list, tuple)) and len(msg) == 2:
            sanitized_history.append({"role": "user", "content": msg[0]})
            sanitized_history.append({"role": "assistant", "content": msg[1]})
        elif isinstance(msg, dict):
            sanitized_history.append(msg)
        else:
            role = getattr(msg, "role", None)
            content = getattr(msg, "content", None)
            if role and content:
                sanitized_history.append({"role": role, "content": content})
    history = sanitized_history

    if not history or history[-1].get("role") != "user":
        return history

    raw_content = history[-1].get("content", "")
    message = extract_text(raw_content).strip()
    if not message:
        return history

    if qa_engine is None:
        history.append({
            "role": "assistant",
            "content": "⚠️ Please upload and process documents before asking questions."
        })
        return history

    chat_history = []
    for msg in history[:-1]:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            chat_history.append(HumanMessage(content=extract_text(content)))
        elif role == "assistant":
            chat_history.append(AIMessage(content=extract_text(content)))

    answer, sources = qa_engine.ask(message, chat_history)
    if sources:
        answer += "\n\n**Sources:** " + "; ".join(sources)

    history.append({"role": "assistant", "content": answer})
    return history


def clear_chat():
    return [], ""


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="slate").set(
    block_shadow="*shadow_drop_lg",
    button_large_radius="10px",
    input_radius="10px",
)

CUSTOM_CSS = """
.gradio-container {max-width: 1150px !important; margin: auto;}
#title {text-align: center; margin-bottom: 0;}
#subtitle {text-align: center; color: var(--body-text-color-subdued); margin-top: 4px;}
#status_box textarea {font-weight: 600;}
"""

with gr.Blocks(title="DocuMind — PDF QA Assistant") as demo:
    gr.Markdown("# 📚 DocuMind", elem_id="title")
    gr.Markdown(
        "Ask natural-language questions about your document library — powered by LangChain + an LLM.",
        elem_id="subtitle",
    )

    with gr.Row():
        # ---- Left column: ingestion ----
        with gr.Column(scale=1, min_width=320):
            gr.Markdown("### 1 · Upload documents")
            file_input = gr.File(
                label="Document file(s)",
                file_types=[".pdf", ".csv", ".docx", ".doc"],
                file_count="multiple",
            )
            process_btn = gr.Button("🔍 Process documents", variant="primary")
            status_box = gr.Textbox(label="Status", interactive=False, elem_id="status_box")

            gr.Markdown("### 2 · Current settings")
            gr.Markdown(
                f"- **LLM:** `{Config.LLM_MODEL}`\n"
                f"- **Embeddings:** `{Config.EMBEDDING_MODEL}`\n"
                f"- **Chunk size / overlap:** `{Config.CHUNK_SIZE}` / `{Config.CHUNK_OVERLAP}`\n"
                f"- **Chunks retrieved per query:** `{Config.RETRIEVER_K}`"
            )

        # ---- Right column: chat ----
        with gr.Column(scale=2, min_width=480):
            gr.Markdown("### 3 · Ask questions")
            chatbot = gr.Chatbot(height=500, label="Q&A Assistant", buttons=["copy"])
            msg = gr.Textbox(
                label="Your question",
                placeholder="Upload and process documents first...",
                interactive=False,
            )
            with gr.Row():
                submit_btn = gr.Button("Send", variant="primary")
                clear_btn = gr.Button("Clear chat")

    # ---- Wiring ----
    process_btn.click(process_files, inputs=[file_input], outputs=[status_box, msg])
    msg.submit(user_message, inputs=[msg, chatbot], outputs=[msg, chatbot], queue=False).then(
        respond, inputs=[chatbot], outputs=[chatbot]
    )
    submit_btn.click(user_message, inputs=[msg, chatbot], outputs=[msg, chatbot], queue=False).then(
        respond, inputs=[chatbot], outputs=[chatbot]
    )
    clear_btn.click(clear_chat, outputs=[chatbot, msg])

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CUSTOM_CSS, share=True)