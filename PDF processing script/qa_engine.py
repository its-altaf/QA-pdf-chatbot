"""
Builds a history-aware, retrieval-augmented QA chain.

Two sub-chains are combined:
1. A history-aware retriever that rewrites follow-up questions into
   standalone questions before hitting the vector store.
2. A "stuff documents" chain that feeds retrieved chunks + the question
   to the LLM and produces the final answer.
"""
import os
from typing import List, Tuple

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from config import Config

CONDENSE_QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given a chat history and the latest user question which might reference "
            "context in the chat history, reformulate it into a standalone question "
            "that can be understood without the chat history. Do NOT answer the "
            "question — just reformulate it if needed, otherwise return it as is.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a precise, helpful assistant that answers questions strictly "
            "using the provided document context. If the answer is not contained "
            "in the context, say clearly that the documents don't contain enough "
            "information to answer. Be concise and well-structured.\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


class QAEngine:
    def __init__(self, retriever):
        # Build primary and fallback models based on available API keys
        llms = []

        # 1. Google Gemini (primary)
        if Config.GOOGLE_API_KEY:
            gemini_llm = ChatGoogleGenerativeAI(
                model=Config.LLM_MODEL,
                temperature=Config.TEMPERATURE,
                google_api_key=Config.GOOGLE_API_KEY,
                max_retries=3,  # Failover quickly to fallback model
            )
            llms.append(gemini_llm)

        # 2. OpenAI
        if Config.OPENAI_API_KEY:
            openai_llm = ChatOpenAI(
                model=Config.OPENAI_MODEL,
                temperature=Config.TEMPERATURE,
                api_key=Config.OPENAI_API_KEY,
                max_retries=3,
            )
            llms.append(openai_llm)

        # 3. Groq
        if Config.GROQ_API_KEY:
            try:
                from langchain_groq import ChatGroq
                groq_llm = ChatGroq(
                    model=Config.GROQ_MODEL,
                    temperature=Config.TEMPERATURE,
                    api_key=Config.GROQ_API_KEY,
                    max_retries=3,
                )
            except ImportError:
                groq_llm = ChatOpenAI(
                    model=Config.GROQ_MODEL,
                    temperature=Config.TEMPERATURE,
                    api_key=Config.GROQ_API_KEY,
                    base_url="https://api.groq.com/openai/v1",
                    max_retries=3,
                )
            llms.append(groq_llm)

        # 4. Grok (xAI)
        if Config.GROK_API_KEY or Config.XAI_API_KEY:
            grok_llm = ChatOpenAI(
                model=Config.GROK_MODEL,
                temperature=Config.TEMPERATURE,
                api_key=Config.GROK_API_KEY or Config.XAI_API_KEY,
                base_url="https://api.xai.com/v1",
                max_retries=3,
            )
            llms.append(grok_llm)

        if not llms:
            # Fallback to default Gemini behavior if no API keys are configured (so it doesn't crash on init)
            self.llm = ChatGoogleGenerativeAI(
                model=Config.LLM_MODEL,
                temperature=Config.TEMPERATURE,
                google_api_key=Config.GOOGLE_API_KEY,
                max_retries=6,
            )
        elif len(llms) == 1:
            self.llm = llms[0]
        else:
            # First LLM is primary, rest are fallbacks
            self.llm = llms[0].with_fallbacks(llms[1:])

        history_aware_retriever = create_history_aware_retriever(
            self.llm, retriever, CONDENSE_QUESTION_PROMPT
        )
        combine_docs_chain = create_stuff_documents_chain(self.llm, ANSWER_PROMPT)

        self.chain = create_retrieval_chain(history_aware_retriever, combine_docs_chain)

    def ask(self, question: str, chat_history: List[BaseMessage]) -> Tuple[str, List[str]]:
        result = self.chain.invoke({"input": question, "chat_history": chat_history})
        answer = result["answer"]

        seen = set()
        sources = []
        for doc in result.get("context", []):
            src = os.path.basename(doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page", "?")
            key = (src, page)
            if key not in seen:
                seen.add(key)
                sources.append(f"{src} — page {page}")

        return answer, sources