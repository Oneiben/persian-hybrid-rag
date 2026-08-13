"""
Global configuration for the RAG pipeline.

This module defines all tunable parameters and file paths. Paths are resolved
relative to the project root, making the system portable.
"""

import os

# -----------------------------------------------------------------------------
# Project root resolution
# -----------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))


def _resolve(path: str) -> str:
    """
    Convert a relative path to an absolute path based on PROJECT_ROOT.

    Args:
        path: A string representing a file or directory path.

    Returns:
        The absolute path if the input is relative; otherwise the input unchanged.
    """
    if not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))


# -----------------------------------------------------------------------------
# 1. Data and prompt file locations
# -----------------------------------------------------------------------------

DOCUMENTS_PATTERN = os.path.join("data", "documents", "*.md")
SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.txt")
REWRITE_PROMPT_PATH = os.path.join("prompts", "rewrite_prompt.txt")
SUMMARIZE_PROMPT_PATH = os.path.join("prompts", "summarize_prompt.txt")

# -----------------------------------------------------------------------------
# 2. Model file paths (GGUF format)
# Replace these with the actual paths to your downloaded models.
# -----------------------------------------------------------------------------

EMBEDDING_MODEL_PATH = os.path.join("models", "embedding.gguf")
LLM_MODEL_PATH = os.path.join("models", "llm.gguf")
HELP_MODEL_PATH = os.path.join("models", "helper.gguf")
RERANKER_MODEL_PATH = os.path.join("models", "reranker.gguf")

# -----------------------------------------------------------------------------
# 3. Reranker settings (cross-encoder)
# -----------------------------------------------------------------------------

USE_RERANKER = True
RERANKER_CANDIDATE_COUNT = 10
RERANKER_TOP_K = 5

# -----------------------------------------------------------------------------
# 4. Text chunking separators
# -----------------------------------------------------------------------------

CHUNK_SEPARATORS = ["---"]

# -----------------------------------------------------------------------------
# 5. Embedding model inference parameters
# -----------------------------------------------------------------------------

EMBEDDING_N_BATCH = 512
EMBEDDING_N_CTX = 2048
EMBEDDING_GPU_LAYERS = -1          # -1 = offload all layers to GPU

# -----------------------------------------------------------------------------
# 6. Main LLM inference parameters
# -----------------------------------------------------------------------------

LLM_N_CTX = 2048
LLM_N_THREADS = 4
LLM_TEMPERATURE = 0.5
LLM_TOP_P = 0.9

# -----------------------------------------------------------------------------
# 7. Helper (auxiliary) LLM parameters
# -----------------------------------------------------------------------------

HELP_N_CTX = 2048
HELP_N_THREADS = 2
HELP_GPU_LAYERS = 0

# -----------------------------------------------------------------------------
# 8. Context memory and chat history
# -----------------------------------------------------------------------------

MAX_CONTEXT_TURNS = 4

# -----------------------------------------------------------------------------
# 9. Retrieval and search settings
# -----------------------------------------------------------------------------

RETRIEVAL_K_DOCS = 5                # final number of documents to return
SIMILARITY_THRESHOLD = 0.9
CONFIDENCE_THRESHOLD = 25           # 0–100
RETRIEVAL_K_FALLBACK = 40           # fallback rank for RRF
USE_BM25 = True

# -----------------------------------------------------------------------------
# 10. Generation (LLM output) parameters
# -----------------------------------------------------------------------------

GEN_MAX_TOKENS = 512
GEN_TEMPERATURE = 0.2
GEN_TOP_P = 0.9

# -----------------------------------------------------------------------------
# 11. Fusion weights for dense / sparse retrieval
# -----------------------------------------------------------------------------

WEIGHT_DENSE = 1.5
WEIGHT_SPARSE = 0.5

# -----------------------------------------------------------------------------
# 12. Input token limits
# -----------------------------------------------------------------------------

MAX_USER_TOKEN = 512