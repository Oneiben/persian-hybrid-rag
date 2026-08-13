<div align="center">

# Persian Hybrid RAG

### A Modular, Production-Grade Customer Support Chatbot powered by Hybrid Retrieval-Augmented Generation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-00b894?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![FAISS](https://img.shields.io/badge/Vector_DB-FAISS-00b894?style=for-the-badge)](https://github.com/facebookresearch/faiss)
[![Gradio](https://img.shields.io/badge/UI-Gradio-FF6B35?style=for-the-badge)](https://www.gradio.app/)
[![LLM Local](https://img.shields.io/badge/Inference-Local_%28GGUF%29-6C5CE7?style=for-the-badge)](https://github.com/abetlen/llama-cpp-python)
[![LangChain](https://img.shields.io/badge/Framework-LangChain-1a1a2e?style=for-the-badge)](https://www.langchain.com/)

**No API keys. No cloud dependencies. Full offline inference.**

[Features](#features) · [Demo](#live-demo) · [Architecture](#architecture--pipeline) · [Modularity](#modular-architecture) · [Installation](#installation)

</div>

---

## Overview

Persian Hybrid RAG is a **fully local & offline, modular Retrieval-Augmented Generation system** built for Persian-language customer support. It fuses **dense semantic search (FAISS)** with **sparse lexical search (BM25)** and an optional **cross-encoder reranker** — all orchestrated through a single configuration file.

The core engineering thesis: **every component is switchable without touching application code.** Toggle BM25 off. Swap the reranker. Change chunking strategies. Adjust fusion weights. All via `config.py` or a visual settings UI.

---

## Live Demo

<div align="center">
  <img src="assets/demo-chat.gif" alt="Chatbot Demo"/>
</div>

---

## Features

| Capability | Detail |
|---|---|
| **Hybrid Retrieval** | FAISS (dense) + BM25 (sparse) with Reciprocal Rank Fusion |
| **Optional Reranker** | Cross-encoder reranker via GGUF — toggle on/off |
| **Modular Config** | Boolean flags for every component — zero code changes |
| **Query Rewriting** | LLM-powered follow-up detection & context enrichment |
| **Conversation Memory** | Auto-summarization after configurable turn threshold |
| **Guardrails** | Deterministic rule-based input moderation (no LLM cost) |
| **Persian NLP** | Native tokenization, numeral normalization, Arabic↔Persian char mapping |
| **Streaming UI** | Gradio ChatInterface with RTL support and ocean theme |
| **Fully Local** | All models loaded via `llama-cpp-python` — no API keys, no cloud |
| **Settings UI** | Visual config editor for model paths and all modular parameters |

---

## Architecture & Pipeline

<div align="center">
  <img src="assets/architecture.png" alt="System Architecture" width="400">
</div>

---

### Core Modules

| Module | File | Responsibility |
|---|---|---|
| `RAGApplication` | `src/main.py` | Orchestrator — document ingestion, model loading, chat loop |
| `Retriever` | `src/retriever.py` | Hybrid search, RRF fusion, confidence scoring |
| `ContextProcessor` | `src/context_processor.py` | History management, query rewriting, topic detection |
| `Guardrail` | `src/guardrails.py` | Input classification & moderation |
| `LocalEmbeddings` | `src/main.py` | LangChain-compatible embedding wrapper for GGUF models |

---

## Modular Architecture

This is the star of the project. Every pipeline component is controlled by a **single boolean flag** in `src/config.py`:

```python
# Toggle BM25 sparse retrieval
USE_BM25 = True

# Toggle cross-encoder reranker
USE_RERANKER = True
```

### What Happens When You Toggle

| Flag | `True` (Default) | `False` |
|---|---|---|
| `USE_BM25` | FAISS + BM25 with RRF fusion | FAISS-only dense retrieval |
| `USE_RERANKER` | Cross-encoder reranks top candidates | Candidates pass through in original order |

### Beyond Toggles

Modularity extends beyond on/off switches:

- **Chunking strategy** — Define `CHUNK_SIZE` + `CHUNK_OVERLAP` for recursive character splitting, or omit them to fall back to separator-based splitting
- **Fusion weights** — Adjust `DENSE_WEIGHT` and `SPARSE_WEIGHT` to control RRF balance
- **Confidence thresholds** — Tune `CONFIDENCE_THRESHOLD` and `FALLBACK_K` for retrieval sensitivity
- **Model paths** — Point to any GGUF model for embedding, LLM, helper, or reranker independently

**Engineering rationale:** This design enables A/B testing of retrieval strategies, cost profiling per component, and graceful degradation — all without branching or refactoring.

---

## Installation

### Prerequisites

**Required:**
- **Python 3.10+**
- **Embedding model** — GGUF format, e.g. `models/embedding.gguf`
- **LLM for generation** — GGUF format, e.g. `models/llm.gguf`
- **Helper model** — GGUF format, e.g. `models/helper.gguf`. Handles query rewriting and conversation summarization — two critical pipeline stages. You can point this to a smaller, faster model (e.g. a 7B variant) to cut latency on these auxiliary tasks, or reuse your main LLM if you prefer a single-model setup.

**Optional:**
- **Reranker model** (`models/reranker.gguf`) — Cross-encoder that reorders fused retrieval results. Without it, the pipeline skips reranking and returns candidates in their original fusion order. Enable this if precision matters more than throughput.

### Quick Start

**1. Clone the repository**

```bash
git clone https://github.com/Oneiben/persian-hybrid-rag.git
cd persian-hybrid-rag
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Add your knowledge base**

Drop your markdown files into `data/documents/`:

```bash
mkdir -p data/documents
cp your-knowledge-base/*.md data/documents/
```

**5. Add your models**

Place your GGUF files into `models/`:

```bash
mkdir -p models
cp /path/to/embedding.gguf /path/to/llm.gguf /path/to/helper.gguf models/
```

**6. Configure model paths and tune parameters**

You can set model paths two ways — manually in step 5, or visually through the settings UI. Launch it and point each slot to your GGUF files:

```bash
python src/settings_ui.py
```

<div align="center">
  <img src="assets/demo-config-llm.gif" alt="Configuring LLM Path"/>
</div>

---

## Usage 

### Chat UI 

```bash 
python src/main.py 
``` 

Launches a Gradio `ChatInterface` at `http://localhost:7860` . Drop in a Persian query, get a streaming response grounded in your documents. The UI supports RTL text, cached examples, and an ocean theme out of the box. 

### Settings UI 

```bash 
python src/settings_ui.py 
``` 

Opens a tabbed Gradio config editor at `http://localhost:7861` . Every tunable parameter — model paths, chunking strategy, retrieval thresholds, fusion weights, generation settings — lives here. Hit save and the changes are written directly to `config.py` for the next run. 

<div align="center">
  <img src="assets/settings-ui.png" alt="Settings UI"/>
</div>

### Programmatic Usage 

```python
from src.config import *
from src.main import RAGApplication

app = RAGApplication()

async for chunk in app.ask_chatbot("قیمت این محصول چنده؟", []):
    print(chunk, end="")
```

`ask_chatbot` is an async generator. Each `chunk` is a token — iterate and print (or stream to a WebSocket) however you need.

---

## Project Structure

```
persian-hybrid-rag/
├── assets/                               # Visual assets for documentation
│   ├── architecture.svg
│   ├── demo-chat.gif
│   ├── demo-config-llm.gif
│   └── settings-ui.png
├── presentation/                         # Project slide deck
│   └── Persian-AI-Customer-Support.pdf
├── prompts/                              # LLM prompt templates
│   ├── rewrite_prompt.txt                # Query rewriting decision engine
│   ├── summarize_prompt.txt              # Conversation memory summarizer
│   └── system_prompt.txt                 # Assistant persona & rules
├── src/
│   ├── config.py                         # Central configuration (all toggles & params)
│   ├── context_processor.py              # Chat history & query rewriting
│   ├── guardrails.py                     # Input moderation
│   ├── main.py                           # Application entry point & Gradio UI
│   ├── retriever.py                      # Hybrid retrieval engine (FAISS + BM25 + Reranker)
│   └── settings_ui.py                    # Visual configuration editor
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `llama-cpp-python` | Local GGUF model inference (LLM + embeddings + reranker) |
| `faiss-cpu` | Dense vector similarity search |
| `langchain-core` / `langchain-community` | Document loading, text splitting, vector store abstraction |
| `langchain-text-splitters` | Recursive character text splitting |
| `gradio` | Web-based chat & settings UI |
| `rank-bm25` | BM25Okapi sparse retrieval |
| `hazm` | Persian NLP (tokenization, stemming, normalization) |
| `numpy` | Numerical operations |

---

## Key Design Decisions

- **No external APIs** — Everything runs locally. No OpenAI keys, no cloud vector DBs, no rate limits.
- **Config-as-code** — `config.py` is the single source of truth. The settings UI writes directly to it, eliminating config drift.
- **Parallel retrieval** — FAISS and BM25 run concurrently via `ThreadPoolExecutor`, minimizing latency.
- **Confidence gating** — Retrieval results below a configurable threshold trigger a graceful fallback instead of hallucinated answers.
- **Background summarization** — Context compaction runs as a fire-and-forget `asyncio.Task`, never blocking the response stream.

---

## Contributing 

Contributions are welcome! If you have suggestions or improvements, feel free to fork the repository and create a pull request. 

### Steps to Contribute

1. Fork the repository. 

2. Create a new branch: 

```bash 
git checkout -b feature-name 
``` 

3. Commit your changes: 

```bash 
git commit -m "Description of changes" 
``` 

4. Push the changes and open a pull request. 

---

##  Presentation

A comprehensive slide deck covering the system architecture, modular design philosophy, and real-world deployment considerations is available [here](presentation/Persian-AI-Customer-Support.pdf).

---

## License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

---