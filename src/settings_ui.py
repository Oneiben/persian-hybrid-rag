"""
Configuration UI for the RAG pipeline.

Provides a Gradio web interface to inspect and modify settings
directly inside config.py.
"""

import gradio as gr
import os
import re
import asyncio

import config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))


def to_relative(path):
    """Converts an absolute path back to a project-relative path for the UI."""
    if not path:
        return path

    if not os.path.isabs(path):
        return path

    try:
        return os.path.relpath(path, PROJECT_ROOT)
    except ValueError:
        return path


def get_initial(var_name):
    """Gets a config value, converting paths to relative for the UI."""
    val = getattr(config, var_name, None)
    if isinstance(val, str) and ("path" in var_name.lower() or "pattern" in var_name.lower()):
        return to_relative(val)
    return val


# Load initial values for the UI
initial_cfg = {
    "documents_pattern": get_initial("DOCUMENTS_PATTERN"),
    "system_prompt_path": get_initial("SYSTEM_PROMPT_PATH"),
    "rewrite_prompt_path": get_initial("REWRITE_PROMPT_PATH"),
    "summarize_prompt_path": get_initial("SUMMARIZE_PROMPT_PATH"),
    "llm_model_path": get_initial("LLM_MODEL_PATH"),
    "help_model_path": get_initial("HELP_MODEL_PATH"),
    "embedding_model_path": get_initial("EMBEDDING_MODEL_PATH"),
    "reranker_model_path": get_initial("RERANKER_MODEL_PATH"),
    "use_reranker": get_initial("USE_RERANKER"),
    "reranker_candidate_count": get_initial("RERANKER_CANDIDATE_COUNT"),
    "reranker_top_k": get_initial("RERANKER_TOP_K"),
    "chunk_separators": get_initial("CHUNK_SEPARATORS"),
    "embedding_n_batch": get_initial("EMBEDDING_N_BATCH"),
    "embedding_n_ctx": get_initial("EMBEDDING_N_CTX"),
    "embedding_gpu_layers": get_initial("EMBEDDING_GPU_LAYERS"),
    "llm_n_ctx": get_initial("LLM_N_CTX"),
    "llm_n_threads": get_initial("LLM_N_THREADS"),
    "llm_temperature": get_initial("LLM_TEMPERATURE"),
    "llm_top_p": get_initial("LLM_TOP_P"),
    "help_n_ctx": get_initial("HELP_N_CTX"),
    "help_n_threads": get_initial("HELP_N_THREADS"),
    "help_gpu_layers": get_initial("HELP_GPU_LAYERS"),
    "max_context_turns": get_initial("MAX_CONTEXT_TURNS"),
    "retrieval_k_docs": get_initial("RETRIEVAL_K_DOCS"),
    "similarity_threshold": get_initial("SIMILARITY_THRESHOLD"),
    "confidence_threshold": get_initial("CONFIDENCE_THRESHOLD"),
    "retrieval_k_fallback": get_initial("RETRIEVAL_K_FALLBACK"),
    "use_bm25_lexical": get_initial("USE_BM25_LEXICAL"),
    "gen_max_tokens": get_initial("GEN_MAX_TOKENS"),
    "gen_temperature": get_initial("GEN_TEMPERATURE"),
    "gen_top_p": get_initial("GEN_TOP_P"),
    "weight_dense": get_initial("WEIGHT_DENSE"),
    "weight_sparse": get_initial("WEIGHT_SPARSE"),
    "max_user_token": get_initial("MAX_USER_TOKEN"),
}

initial_chunk_separators = initial_cfg.get("chunk_separators", ["---"])
initial_chunk_separators_str = (
    ", ".join(initial_chunk_separators)
    if isinstance(initial_chunk_separators, list)
    else str(initial_chunk_separators)
)


def update_config_py(config_data):
    """Safely updates the editable section of config.py without breaking syntax."""
    config_py_path = os.path.join(BASE_DIR, "config.py")
    if not os.path.exists(config_py_path):
        return

    with open(config_py_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    key_to_var = {
        "documents_pattern": "DOCUMENTS_PATTERN", "system_prompt_path": "SYSTEM_PROMPT_PATH",
        "rewrite_prompt_path": "REWRITE_PROMPT_PATH", "summarize_prompt_path": "SUMMARIZE_PROMPT_PATH",
        "embedding_model_path": "EMBEDDING_MODEL_PATH", "llm_model_path": "LLM_MODEL_PATH",
        "help_model_path": "HELP_MODEL_PATH", "reranker_model_path": "RERANKER_MODEL_PATH",
        "use_reranker": "USE_RERANKER", "reranker_candidate_count": "RERANKER_CANDIDATE_COUNT",
        "reranker_top_k": "RERANKER_TOP_K", "chunk_separators": "CHUNK_SEPARATORS",
        "embedding_n_batch": "EMBEDDING_N_BATCH", "embedding_n_ctx": "EMBEDDING_N_CTX",
        "embedding_gpu_layers": "EMBEDDING_GPU_LAYERS", "llm_n_ctx": "LLM_N_CTX",
        "llm_n_threads": "LLM_N_THREADS", "llm_temperature": "LLM_TEMPERATURE",
        "llm_top_p": "LLM_TOP_P", "help_n_ctx": "HELP_N_CTX", "help_n_threads": "HELP_N_THREADS",
        "help_gpu_layers": "HELP_GPU_LAYERS", "max_context_turns": "MAX_CONTEXT_TURNS",
        "retrieval_k_docs": "RETRIEVAL_K_DOCS", "similarity_threshold": "SIMILARITY_THRESHOLD",
        "confidence_threshold": "CONFIDENCE_THRESHOLD", "retrieval_k_fallback": "RETRIEVAL_K_FALLBACK",
        "use_bm25_lexical": "USE_BM25", "gen_max_tokens": "GEN_MAX_TOKENS",
        "gen_temperature": "GEN_TEMPERATURE", "gen_top_p": "GEN_TOP_P",
        "weight_dense": "WEIGHT_DENSE", "weight_sparse": "WEIGHT_SPARSE", "max_user_token": "MAX_USER_TOKEN",
    }

    def format_value(val):
        if isinstance(val, bool):
            return "True" if val else "False"
        elif isinstance(val, list):
            return repr(val)
        elif isinstance(val, str):
            return repr(val)
        else:
            return str(val)

    new_lines = []
    for line in lines:
        matched = False
        for ui_key, var_name in key_to_var.items():
            # Match exactly "VAR_NAME = " at the start of the line
            if re.match(rf'^\s*{var_name}\s*=', line):
                indent = re.match(r'^(\s*)', line).group(1)
                new_val = format_value(config_data.get(ui_key))
                new_lines.append(f"{indent}{var_name} = {new_val}\n")
                matched = True
                break

        if not matched:
            new_lines.append(line)

    with open(config_py_path, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)


async def save_config(
    docs_pattern, sys_prompt, rewrite_prompt, summarize_prompt,
    llm_path, help_model_path, emb_path, reranker_path,
    use_reranker, reranker_candidates, reranker_top_k,
    chunk_seps_str,
    emb_n_batch, emb_n_ctx, emb_gpu_layers,
    llm_ctx, llm_threads, llm_temp, llm_top_p,
    help_ctx, help_threads, help_gpu_layers,
    max_ctx_turns,
    ret_k_docs, sim_threshold, conf_threshold, ret_k_fallback, use_bm25,
    w_dense, w_sparse,
    gen_tokens, gen_temp, gen_top_p,
    max_user_token
):
    chunk_seps_list = [s.strip() for s in chunk_seps_str.split(",") if s.strip()]

    config_data = {
        "documents_pattern": docs_pattern,
        "system_prompt_path": sys_prompt,
        "rewrite_prompt_path": rewrite_prompt,
        "summarize_prompt_path": summarize_prompt,
        "llm_model_path": llm_path,
        "help_model_path": help_model_path,
        "embedding_model_path": emb_path,
        "reranker_model_path": reranker_path,
        "use_reranker": bool(use_reranker),
        "reranker_candidate_count": int(reranker_candidates),
        "reranker_top_k": int(reranker_top_k),
        "chunk_separators": chunk_seps_list,
        "embedding_n_batch": int(emb_n_batch),
        "embedding_n_ctx": int(emb_n_ctx),
        "embedding_gpu_layers": int(emb_gpu_layers),
        "llm_n_ctx": int(llm_ctx),
        "llm_n_threads": int(llm_threads),
        "llm_temperature": float(llm_temp),
        "llm_top_p": float(llm_top_p),
        "help_n_ctx": int(help_ctx),
        "help_n_threads": int(help_threads),
        "help_gpu_layers": int(help_gpu_layers),
        "max_context_turns": int(max_ctx_turns),
        "retrieval_k_docs": int(ret_k_docs),
        "similarity_threshold": float(sim_threshold),
        "confidence_threshold": int(conf_threshold),
        "retrieval_k_fallback": int(ret_k_fallback),
        "use_bm25_lexical": bool(use_bm25),
        "weight_dense": float(w_dense),
        "weight_sparse": float(w_sparse),
        "gen_max_tokens": int(gen_tokens),
        "gen_temperature": float(gen_temp),
        "gen_top_p": float(gen_top_p),
        "max_user_token": int(max_user_token),
    }

    update_config_py(config_data)

    yield "✅ Configuration Saved to config.py!"
    await asyncio.sleep(2)
    yield ""


with gr.Blocks(title="System Configuration", theme=gr.themes.Soft()) as ui:
    gr.Markdown("# ⚙️ RAG System Configuration")

    with gr.Row():
        save_status = gr.Textbox(label="Status", interactive=False)

    with gr.Tab("📂 File & Prompt Paths"):
        docs_pattern = gr.Textbox(label="Documents Pattern", value=initial_cfg.get("documents_pattern"))
        sys_prompt = gr.Textbox(label="System Prompt Path", value=initial_cfg.get("system_prompt_path"))
        rewrite_prompt = gr.Textbox(label="Rewrite Prompt Path", value=initial_cfg.get("rewrite_prompt_path"))
        summarize_prompt = gr.Textbox(label="Summarize Prompt Path", value=initial_cfg.get("summarize_prompt_path"))

    with gr.Tab("💾 Model Paths"):
        llm_path = gr.Textbox(label="LLM Model Path", value=initial_cfg.get("llm_model_path"))
        help_model_path = gr.Textbox(label="Help Model Path", value=initial_cfg.get("help_model_path"))
        emb_path = gr.Textbox(label="Embedding Model Path", value=initial_cfg.get("embedding_model_path"))
        reranker_path = gr.Textbox(label="Reranker Model Path", value=initial_cfg.get("reranker_model_path"))

    with gr.Tab("🧱 Chunking & General"):
        chunk_separators = gr.Textbox(label="Chunk Separators (comma-separated)", value=initial_chunk_separators_str)
        max_user_token = gr.Slider(64, 2048, step=64, label="Max User Input Token Limit", value=initial_cfg.get("max_user_token"))

    with gr.Tab("🧬 Embedding Settings"):
        emb_n_batch = gr.Slider(64, 2048, step=64, label="Embedding Batch size (N_BATCH)", value=initial_cfg.get("embedding_n_batch"))
        emb_n_ctx = gr.Slider(256, 8192, step=256, label="Embedding Context Window (N_CTX)", value=initial_cfg.get("embedding_n_ctx"))
        emb_gpu_layers = gr.Slider(-1, 100, step=1, label="Embedding GPU Layers Offloaded (-1 for maximum)", value=initial_cfg.get("embedding_gpu_layers"))

    with gr.Tab("🤖 LLM Parameters"):
        with gr.Row():
            llm_ctx = gr.Slider(512, 8192, step=256, label="LLM Context Window (N_CTX)", value=initial_cfg.get("llm_n_ctx"))
            llm_threads = gr.Slider(1, 16, step=1, label="LLM CPU Threads", value=initial_cfg.get("llm_n_threads"))
        with gr.Row():
            llm_temp = gr.Slider(0.0, 2.0, step=0.05, label="LLM Temperature", value=initial_cfg.get("llm_temperature"))
            llm_top_p = gr.Slider(0.0, 1.0, step=0.05, label="LLM Top-P", value=initial_cfg.get("llm_top_p"))
        max_ctx_turns = gr.Slider(1, 20, step=1, label="Max Context Turns Before Summarization", value=initial_cfg.get("max_context_turns"))

        gr.Markdown("### Help Model Settings")
        with gr.Row():
            help_ctx = gr.Slider(512, 8192, step=256, label="Help Model Context Window (N_CTX)", value=initial_cfg.get("help_n_ctx"))
            help_threads = gr.Slider(1, 16, step=1, label="Help Model CPU Threads", value=initial_cfg.get("help_n_threads"))
        help_gpu_layers = gr.Slider(-1, 100, step=1, label="Help Model GPU Layers Offloaded", value=initial_cfg.get("help_gpu_layers"))

    with gr.Tab("🔍 Retrieval & Search"):
        use_bm25 = gr.Checkbox(label="Use BM25 Lexical Search (Hybrid)", value=initial_cfg.get("use_bm25_lexical"))
        with gr.Row():
            ret_k_docs = gr.Slider(1, 100, step=1, label="Retrieval K Docs (Limit)", value=initial_cfg.get("retrieval_k_docs"))
            ret_k_fallback = gr.Slider(1, 100, step=1, label="Retrieval Fallback K Docs", value=initial_cfg.get("retrieval_k_fallback"))
        with gr.Row():
            sim_threshold = gr.Slider(0.0, 1.0, step=0.01, label="FAISS Similarity Threshold", value=initial_cfg.get("similarity_threshold"))
            conf_threshold = gr.Slider(0, 100, step=1, label="Confidence Threshold", value=initial_cfg.get("confidence_threshold"))
        with gr.Row():
            w_dense = gr.Slider(0.0, 5.0, step=0.1, label="Dense Fusion Weight (FAISS)", value=initial_cfg.get("weight_dense"))
            w_sparse = gr.Slider(0.0, 5.0, step=0.1, label="Sparse Fusion Weight (BM25)", value=initial_cfg.get("weight_sparse"))

    with gr.Tab("📊 Reranker & Generation"):
        use_reranker = gr.Checkbox(label="Enable Reranker Support", value=initial_cfg.get("use_reranker"))
        with gr.Row():
            reranker_candidates = gr.Slider(1, 100, step=1, label="Reranker Initial Candidates", value=initial_cfg.get("reranker_candidate_count"))
            reranker_top_k = gr.Slider(1, 50, step=1, label="Reranker Top K Kept", value=initial_cfg.get("reranker_top_k"))
        with gr.Row():
            gen_tokens = gr.Slider(32, 2048, step=32, label="Max Generation Tokens", value=initial_cfg.get("gen_max_tokens"))
            gen_temp = gr.Slider(0.0, 2.0, step=0.05, label="Generation Temperature", value=initial_cfg.get("gen_temperature"))
        gen_top_p = gr.Slider(0.0, 1.0, step=0.05, label="Generation Top-P", value=initial_cfg.get("gen_top_p"))

    save_btn = gr.Button("💾 Save Configuration", variant="primary")

    save_btn.click(
        fn=save_config,
        inputs=[
            docs_pattern, sys_prompt, rewrite_prompt, summarize_prompt,
            llm_path, help_model_path, emb_path, reranker_path,
            use_reranker, reranker_candidates, reranker_top_k,
            chunk_separators,
            emb_n_batch, emb_n_ctx, emb_gpu_layers,
            llm_ctx, llm_threads, llm_temp, llm_top_p,
            help_ctx, help_threads, help_gpu_layers,
            max_ctx_turns,
            ret_k_docs, sim_threshold, conf_threshold, ret_k_fallback, use_bm25,
            w_dense, w_sparse,
            gen_tokens, gen_temp, gen_top_p,
            max_user_token
        ],
        outputs=save_status
    )


if __name__ == "__main__":
    ui.launch()