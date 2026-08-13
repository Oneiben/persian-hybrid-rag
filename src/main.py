"""
Main application entry point for the RAG pipeline.

Orchestrates document ingestion, model loading, retrieval, and the Gradio
chat interface. Provides an asynchronous chatbot with guardrails, context
management, and hybrid retrieval.
"""

import sys
import os
import glob
import json
import asyncio
import logging
import warnings

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from llama_cpp import Llama
import gradio as gr

# Suppress specific third-party warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="starlette")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# Ensure the 'src' directory is in the Python path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
if os.path.exists(SRC_DIR) and SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import importlib
import config
importlib.reload(config)
from guardrails import Guardrail
from context_processor import ContextProcessor
from retriever import Retriever


class LocalEmbeddings(Embeddings):
    """
    Wrapper for llama_cpp embeddings to comply with LangChain's Embeddings interface.

    This class normalizes embedding vectors and provides both document and query
    embedding methods.
    """

    def __init__(self, model: Llama):
        self.model = model

    def _normalize(self, embedding: list) -> list:
        """Normalize a vector to unit length."""
        vec = np.array(embedding, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of documents."""
        result = self.model.create_embedding(texts)
        return [self._normalize(item["embedding"]) for item in result["data"]]

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a single query string."""
        result = self.model.create_embedding(text)
        return self._normalize(result["data"][0]["embedding"])


class RAGApplication:
    """
    Main application class encapsulating the RAG pipeline and Gradio UI.

    Manages:
        - Document loading and chunking
        - Model initialization (embedding + LLM)
        - FAISS vector store construction
        - Guardrails, context processing, and retrieval
        - Async chat handling with streaming responses
    """

    def __init__(self):
        logger.info("Initializing RAG system...")
        self.session_states: dict[str, str] = {}

        self.documents = self._load_and_chunk_documents()
        self.embedding_model, self.llm_model = self._initialize_models()

        self.embeddings = LocalEmbeddings(self.embedding_model)
        self.vectorstore = self._build_vectorstore()

        self.system_prompt = self._load_system_prompt()

        self.guardrail_system = Guardrail()
        self.context_system = ContextProcessor(
            llm_model=self.llm_model,
            max_turns=config.MAX_CONTEXT_TURNS
        )
        self.search_engine = Retriever(
            raw_documents=self.documents,
            vector_store=self.vectorstore,
            similarity_threshold=config.SIMILARITY_THRESHOLD,
            k_fallback=config.RETRIEVAL_K_FALLBACK,
            use_bm25=config.USE_BM25
        )
        logger.info("System initialization completed successfully.")

    def _load_and_chunk_documents(self) -> list[Document]:
        """
        Load markdown documents and split them into chunks based on configuration.

        If CHUNK_SIZE and CHUNK_OVERLAP are defined, uses RecursiveCharacterTextSplitter.
        Otherwise falls back to simple separator-based chunking.
        """
        files = glob.glob(config.DOCUMENTS_PATTERN)
        logger.info(f"Discovered {len(files)} target markdown files.")

        documents = []
        use_chunk_splitter = hasattr(config, 'CHUNK_SIZE') and hasattr(config, 'CHUNK_OVERLAP')

        if use_chunk_splitter:
            logger.info("Using RecursiveCharacterTextSplitter for chunking.")
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP,
                separators=config.SPLITTER_SEPARATORS,
                length_function=len,
                is_separator_regex=False,
            )
            for file_path in files:
                with open(file_path, "r", encoding="utf-8") as f:
                    chunks = text_splitter.split_text(f.read())

                for chunk in chunks:
                    if clean_chunk := chunk.strip():
                        documents.append(Document(
                            page_content=clean_chunk,
                            metadata={"source": os.path.basename(file_path)}
                        ))
        else:
            logger.info("Falling back to simple separator-based chunking.")
            separators = getattr(config, 'CHUNK_SEPARATORS', ["---"])
            sep = separators[0] if separators else "---"

            for file_path in files:
                with open(file_path, "r", encoding="utf-8") as f:
                    raw_chunks = f.read().split(sep)

                for chunk in raw_chunks:
                    if (clean_chunk := chunk.strip()) and clean_chunk != sep:
                        documents.append(Document(
                            page_content=clean_chunk,
                            metadata={"source": os.path.basename(file_path)}
                        ))

        logger.info(f"Total generated chunks: {len(documents)}")
        return documents

    def _initialize_models(self) -> tuple[Llama, Llama]:
        """Initialize the embedding and main LLM models using llama_cpp."""
        logger.info("Loading GGUF models into memory...")

        embedding_model = Llama(
            model_path=config.EMBEDDING_MODEL_PATH,
            embedding=True,
            n_batch=config.EMBEDDING_N_BATCH,
            n_ctx=config.EMBEDDING_N_CTX,
            n_gpu_layers=config.EMBEDDING_GPU_LAYERS,
            verbose=False
        )

        llm_model = Llama(
            model_path=config.LLM_MODEL_PATH,
            n_ctx=config.LLM_N_CTX,
            n_threads=config.LLM_N_THREADS,
            verbose=False,
            temperature=config.LLM_TEMPERATURE,
            top_p=config.LLM_TOP_P
        )

        logger.info("Models loaded successfully.")
        return embedding_model, llm_model

    def _build_vectorstore(self) -> FAISS:
        """Build the FAISS vector store from the chunked documents."""
        logger.info("Building FAISS index with Cosine similarity...")
        return FAISS.from_documents(
            self.documents,
            self.embeddings,
            distance_strategy=DistanceStrategy.COSINE
        )

    def _load_system_prompt(self) -> str:
        """Read the system prompt from the configured file path."""
        with open(config.SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
            return f.read()

    async def ask_chatbot(self, message: str, history: list | None = None):
        """
        Async generator handling the chat flow, retrieval, and streaming response.

        Steps:
            1. Guardrails check
            2. Query rewriting with context
            3. Hybrid retrieval (dense + sparse)
            4. Confidence threshold check
            5. Prompt construction with system prompt and retrieved context
            6. Streaming LLM response
            7. Background context summarization
        """
        if history is None:
            history = []

        session_id = "gradio_main_session"
        if session_id not in self.session_states:
            self.session_states[session_id] = ""

        # 1. Guardrails Check
        if guard_response := self.guardrail_system.check_input(message, history=history):
            yield guard_response
            return

        current_summary = self.session_states[session_id]

        # 2. Query Rewriting
        search_query = await asyncio.to_thread(
            self.context_system.rewrite_query, message, history, current_summary
        )
        logger.debug(f"Rewritten Search Query: {search_query}")

        # 3. Context Retrieval
        context, confidence_score = await self.search_engine.aretrieve_and_build_context(
            search_query, k_docs=config.RETRIEVAL_K_DOCS
        )
        logger.info(f"Retrieval Confidence Score: {confidence_score}%")

        # 4. Confidence Threshold Check
        if confidence_score < config.CONFIDENCE_THRESHOLD:
            yield "متاسفانه من در این زمینه اطلاعات کافی ندارم.\nموضوع دیگری مد نظرتان هست؟"
            return

        # 5. Prompt Construction
        dynamic_system_prompt = (
            f"{self.system_prompt}\n\n"
            f"[حافظه کمکی از چت‌های خیلی قدیمی]:\n{current_summary}\n\n"
            f"[دانش فنی و مستندات فروشگاه برای پاسخ به سوال فعلی]:\n{context}\n"
        )

        messages = [{"role": "system", "content": dynamic_system_prompt}]

        # Normalize history format (handles both Gradio's tuple/list and dict formats)
        for turn in history:
            if isinstance(turn, dict):
                role = turn.get("role")
                content = turn.get("content", "")
                if isinstance(content, list):
                    text = "\n".join(
                        item.get("text", "") for item in content
                        if isinstance(item, dict) and item.get("type") == "text"
                    )
                else:
                    text = content
                if role in {"user", "assistant"}:
                    messages.append({"role": role, "content": text})

            elif isinstance(turn, (list, tuple)) and len(turn) >= 2:
                messages.append({"role": "user", "content": str(turn[0] or "")})
                messages.append({"role": "assistant", "content": str(turn[1] or "")})

        messages.append({"role": "user", "content": message})

        # 6. Stream LLM Response
        response_chunks = self.llm_model.create_chat_completion(
            messages=messages,
            stream=True,
            temperature=config.GEN_TEMPERATURE,
            top_p=config.GEN_TOP_P,
            max_tokens=config.GEN_MAX_TOKENS
        )

        full_response = ""
        for chunk in response_chunks:
            if "choices" in chunk and len(chunk["choices"]) > 0:
                delta = chunk["choices"][0].get("delta", {})
                if "content" in delta:
                    full_response += delta["content"]
                    yield full_response

        # 7. Background Context Summarization
        def update_context_in_background():
            try:
                remaining_history, new_summary = self.context_system.manage_context(
                    history, current_summary
                )
                self.session_states[session_id] = new_summary
                history.clear()
                history.extend([[user, assistant] for user, assistant in remaining_history])
                logger.info(f"Background context summarized. New summary length: {len(new_summary)}")
            except Exception as e:
                logger.error(f"Background context summarization failed: {e}")

        asyncio.create_task(asyncio.to_thread(update_context_in_background))

    def launch_ui(self):
        """Initialize and launch the Gradio ChatInterface."""
        logger.info("Launching Gradio UI...")

        chat_interface = gr.ChatInterface(
            self.ask_chatbot,
            chatbot=gr.Chatbot(height=750, rtl=True),
            textbox=gr.Textbox(
                placeholder="سوال خود را بنویسید...",
                container=False,
                scale=7,
                rtl=True
            ),
            title="سیستم پشتیبانی هوشمند",
            cache_examples=True,
        )

        chat_interface.launch(theme="ocean", share=False)


if __name__ == "__main__":
    app = RAGApplication()
    app.launch_ui()