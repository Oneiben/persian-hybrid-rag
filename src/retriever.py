"""
Hybrid retrieval logic for the RAG pipeline.

This module combines dense FAISS similarity search, sparse BM25 lexical retrieval,
and optional reranking into a single retrieval workflow. It is responsible for ranking
candidate documents, estimating retrieval confidence, and assembling the context block
that is later passed into the LLM generation stage.
"""

import asyncio
import concurrent.futures

import numpy as np
from rank_bm25 import BM25Okapi
from hazm import word_tokenize as hazm_tokenize
from llama_cpp import Llama

import config


class Retriever:
    """
    Fuse dense, sparse, and optional reranked signals into a coherent context set.

    The retriever maintains a document index for FAISS and BM25, applies hybrid ranking
    heuristics, and computes a confidence score that informs whether the system should
    answer directly or decline with a fallback response. Its outputs are consumed by the
    main orchestrator during the response generation phase.
    """

    def __init__(
        self,
        raw_documents,
        vector_store,
        similarity_threshold=config.SIMILARITY_THRESHOLD,
        k_fallback=65,
        use_bm25=config.USE_BM25,
    ):
        """
        Initialize the retrieval backend, document index, and optional reranker.

        Args:
            raw_documents: Iterable of LangChain documents or document-like objects that
                supply the corpus content and metadata.
            vector_store: FAISS vector store used for dense semantic retrieval.
            similarity_threshold: Minimum fused score required for a document to pass
                the retrieval threshold filter.
            k_fallback: Rank offset used by reciprocal rank fusion and fallback scoring.
            use_bm25: Whether BM25 lexical retrieval should be enabled.
        """
        self.vector_store = vector_store
        self.similarity_threshold = similarity_threshold
        self.k_fallback = k_fallback
        self.use_bm25 = use_bm25
        self.bm25 = None
        self.raw_texts = []
        self.doc_mapping = {}

        self.use_reranker = config.USE_RERANKER
        self.reranker_top_k = config.RERANKER_TOP_K
        self.reranker_candidate_count = config.RERANKER_CANDIDATE_COUNT
        self.reranker = None

        if self.use_reranker:
            print(f"[RERANKER] Loading {config.RERANKER_MODEL_PATH}...")
            self.reranker = Llama(
                model_path=config.RERANKER_MODEL_PATH,
                embedding=True,
                n_ctx=2048,
                n_threads=3,
                verbose=False,
                pooling_type=4,
            )
            print("[RERANKER] Loaded successfully.")
        else:
            print("[RERANKER] Disabled by config.")

        if raw_documents is not None:
            try:
                for doc in raw_documents:
                    content = doc.page_content if hasattr(doc, "page_content") else str(doc)
                    clean_content = content.replace("passage: ", "").strip()
                    self.raw_texts.append(clean_content)
                    self.doc_mapping[clean_content] = doc

                if self.raw_texts and self.use_bm25:
                    tokenized_corpus = [hazm_tokenize(doc.lower()) for doc in self.raw_texts]
                    self.bm25 = BM25Okapi(tokenized_corpus)
                    print("[HYBRID RETRIEVER] BM25 initialized successfully.")
                elif not self.use_bm25:
                    print("[HYBRID RETRIEVER] BM25 disabled. Running on pure FAISS mode.")
            except Exception as e:
                print(f"[HYBRID RETRIEVER ERROR] Initialization failed: {e}")

    def _reciprocal_rank_fusion(
        self,
        dense_results,
        sparse_results,
        top_k,
        weight_dense=config.WEIGHT_DENSE,
        weight_sparse=config.WEIGHT_SPARSE,
    ):
        """
        Fuse dense and sparse candidate lists with reciprocal-rank weighting.

        Args:
            dense_results: Ranked document texts from the dense FAISS retrieval step.
            sparse_results: Ranked document texts from the BM25 lexical retrieval step.
            top_k: Maximum number of fused candidates to retain.
            weight_dense: Relative weight assigned to dense retrieval ranks.
            weight_sparse: Relative weight assigned to sparse retrieval ranks.

        Returns:
            A list of tuples containing fused candidate text and score, sorted by fusion
            strength.

        Notes:
            The method applies a rank-based weighting formula in which higher-ranked
            results contribute more strongly, and the score decays quadratically with rank.
        """
        rrf_scores = {}
        for rank, text in enumerate(dense_results):
            if text not in rrf_scores:
                rrf_scores[text] = 0.0
            rrf_scores[text] += weight_dense * (1.0 / ((self.k_fallback + rank + 1) ** 2)) * 1000

        for rank, text in enumerate(sparse_results):
            if text not in rrf_scores:
                rrf_scores[text] = 0.0
            rrf_scores[text] += weight_sparse * (1.0 / ((self.k_fallback + rank + 1) ** 2)) * 1000

        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]

    def _calculate_confidence(
        self,
        fused_scores,
        k_docs,
        best_dense_score=0.0,
        bm25_hits=None,
        reranker_scores=None,
        sparse_scores=None,
        reranker_raw_scores=None,
    ):
        """
        Estimate retrieval confidence from fused scores and supporting signals.

        Args:
            fused_scores: Fused retrieval scores for the candidate documents.
            k_docs: Target number of documents requested by the caller.
            best_dense_score: Highest raw similarity score produced by the dense retriever.
            bm25_hits: Number of retrieved candidates supported by BM25.
            reranker_scores: Scores produced by the reranker when enabled.
            sparse_scores: Sparse score map from BM25 if available.
            reranker_raw_scores: Raw reranker scores used for signal normalization.

        Returns:
            An integer confidence value in the range 0-100 that reflects retrieval
            quality and support from auxiliary retrieval paths.

        Notes:
            Confidence combines dense similarity, evidence breadth, supporting sparse
            or reranker signals, and the margin between the top and second candidate.
        """
        if not fused_scores:
            return 0

        scores = np.asarray(fused_scores, dtype=np.float32)
        if len(scores) > 1:
            score_min, score_max = float(scores.min()), float(scores.max())
            if score_max > score_min:
                norm_scores = (scores - score_min) / (score_max - score_min)
            else:
                norm_scores = np.ones_like(scores)
        else:
            norm_scores = np.array([1.0], dtype=np.float32)

        top_score = float(norm_scores[0]) if len(norm_scores) > 0 else 0.0
        second_score = float(norm_scores[1]) if len(norm_scores) > 1 else 0.0
        score_gap = max(0.0, top_score - second_score)
        evidence_count = min(len(norm_scores) / max(k_docs, 1), 1.0)

        dense = float(np.clip(best_dense_score, 0.0, 1.0))

        helpers_active = (self.use_bm25 and self.bm25 is not None) or (
            self.use_reranker and self.reranker is not None
        )

        if helpers_active:
            if sparse_scores is not None and len(sparse_scores) > 0:
                sparse_vals = np.array(list(sparse_scores.values()), dtype=np.float32)
                if len(sparse_vals) > 1 and sparse_vals.max() > sparse_vals.min():
                    sparse_signal = float(
                        np.clip(
                            (sparse_vals[0] - sparse_vals.min())
                            / (sparse_vals.max() - sparse_vals.min()),
                            0.0,
                            1.0,
                        )
                    )
                else:
                    sparse_signal = 0.5
            elif bm25_hits is not None:
                sparse_signal = min(float(bm25_hits) / max(k_docs, 1), 1.0)
            else:
                sparse_signal = 0.0

            if reranker_raw_scores is not None and len(reranker_raw_scores) > 0:
                rerank_vals = np.array(reranker_raw_scores, dtype=np.float32)
                if len(rerank_vals) > 1 and rerank_vals.max() > rerank_vals.min():
                    rerank_signal = float(
                        np.clip(
                            (rerank_vals[0] - rerank_vals.min())
                            / (rerank_vals.max() - rerank_vals.min()),
                            0.0,
                            1.0,
                        )
                    )
                else:
                    rerank_signal = 0.5
            elif reranker_scores is not None and len(reranker_scores) > 0:
                rerank_signal = float(np.clip(np.mean(reranker_scores), 0.0, 1.0))
            else:
                rerank_signal = 0.0

            # Combine only the signals from actually active modules
            active_signals = []
            if self.use_bm25 and self.bm25 is not None:
                active_signals.append(sparse_signal)
            if self.use_reranker and self.reranker is not None:
                active_signals.append(rerank_signal)

            support_signal = np.mean(active_signals) if active_signals else 0.0

            confidence = (
                0.50 * dense
                + 0.15 * evidence_count
                + 0.20 * support_signal
                + 0.15 * min(score_gap, 1.0) * dense
            )
            if dense < 0.70 and support_signal < 0.20:
                confidence *= 0.70
        else:
            confidence = (
                0.75 * dense
                + 0.15 * evidence_count
                + 0.10 * min(score_gap, 1.0) * dense
            )
            if dense < 0.50:
                confidence *= 0.80

        return int(np.clip(round(confidence * 100), 0, 100))

    def _run_faiss_search(self, query, k):
        """
        Run dense similarity search against the FAISS vector index.

        Args:
            query: Search string supplied by the caller.
            k: Maximum number of nearest neighbors to retrieve.

        Returns:
            A tuple of dense document texts, raw FAISS results, and the top similarity score.
        """
        try:
            docs_and_scores = self.vector_store.similarity_search_with_score(query, k=k)
            if docs_and_scores:
                best_raw_score = 1.0 / (1.0 + docs_and_scores[0][1])
                dense_texts = [
                    doc.page_content.replace("passage: ", "").strip()
                    for doc, _ in docs_and_scores
                ]
                return dense_texts, docs_and_scores, best_raw_score
            return [], [], 0.0
        except Exception as e:
            print(f"[FAISS THREAD ERROR] {e}")
            return [], [], 0.0

    def _run_bm25_search(self, query, k):
        """
        Run sparse lexical search with BM25 over the indexed document corpus.

        Args:
            query: Search string supplied by the caller.
            k: Maximum number of lexical matches to retain.

        Returns:
            A tuple of ranked document texts and their BM25 score map.
        """
        try:
            tokenized_query = hazm_tokenize(query.lower())
            doc_scores = self.bm25.get_scores(tokenized_query)
            top_indices = np.argsort(doc_scores)[::-1][:k]
            sparse_texts = [self.raw_texts[idx] for idx in top_indices]
            sparse_scores = {self.raw_texts[idx]: doc_scores[idx] for idx in top_indices}
            return sparse_texts, sparse_scores
        except Exception as e:
            print(f"[BM25 THREAD ERROR] {e}")
            return [], {}

    def _score_with_reranker(self, query, texts):
        """
        Rerank a small candidate set with the optional local reranker model.

        Args:
            query: User query used to build reranking pairs.
            texts: Candidate document texts to compare against the query.

        Returns:
            A reranked list of document texts, capped by the configured top-k limit.
        """
        if not texts or self.reranker is None:
            return texts
        try:
            pairs = [f"{query} {doc}" for doc in texts]
            result = self.reranker.create_embedding(pairs)
            scores = [np.array(item["embedding"])[0] for item in result["data"]]
            sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            reranked = [texts[i] for i in sorted_indices[: self.reranker_top_k]]
            print(
                f"[RERANKER] Scores: {[f'{s:.4f}' for s in sorted(scores, reverse=True)[:5]]}"
            )
            return reranked
        except Exception as e:
            print(f"[RERANKER ERROR] {e}. Skipping.")
            return texts[: self.reranker_top_k]

    def _process_retrieval_results(
        self,
        search_query,
        dense_texts,
        docs_and_scores,
        best_raw_score,
        sparse_texts,
        k_docs,
        oversample_k,
    ):
        """
        Fuse candidate documents into a context block and compute retrieval confidence.

        Args:
            search_query: Query used to drive ranking and reranking.
            dense_texts: Dense candidate texts from the FAISS step.
            docs_and_scores: Raw FAISS document-score pairs.
            best_raw_score: Highest raw dense similarity score.
            sparse_texts: Candidate texts returned by BM25.
            k_docs: Number of documents requested by the caller.
            oversample_k: Expanded candidate count used during fusion and reranking.

        Returns:
            A tuple containing the formatted context string and an integer confidence score.
        """
        if self.use_bm25 and self.bm25 is not None and dense_texts:
            fused = self._reciprocal_rank_fusion(
                dense_texts,
                sparse_texts,
                top_k=oversample_k,
            )
            candidates = fused
        else:
            candidates = []
            for doc, raw_score in docs_and_scores[:oversample_k]:
                text = doc.page_content.replace("passage: ", "").strip()
                sim_score = 1.0 / (1.0 + raw_score)
                candidates.append((text, sim_score * 2))

        print(f"[HYBRID RETRIEVER] {len(candidates)} candidates extracted.")

        threshold = self.similarity_threshold
        above = [(t, s) for t, s in candidates if s >= threshold]
        print(f"[THRESHOLD] {len(above)}/{len(candidates)} passed (threshold={threshold})")

        if not above and candidates:
            above = [candidates[0]]
            print("[THRESHOLD FALLBACK] No docs passed threshold. Force keeping the top 1 document.")

        if not above:
            print("[THRESHOLD] No relevant document found.")
            context = """
            [RETRIEVAL_STATUS]
            NO_RELEVANT_DOCUMENT_FOUND

            هیچ سند مرتبطی در پایگاه دانش برای این پرسش پیدا نشد.
            """
            return context.strip(), 0

        bm25_score_map = {}
        if self.use_bm25 and self.bm25 is not None and sparse_texts:
            tokenized_query = hazm_tokenize(search_query.lower())
            doc_scores = self.bm25.get_scores(tokenized_query)
            for idx, text in enumerate(self.raw_texts):
                if idx < len(doc_scores):
                    bm25_score_map[text] = float(doc_scores[idx])

        reranker_scores = None

        if self.use_reranker and self.reranker is not None:
            rerank_input = [t for t, s in above][: self.reranker_candidate_count]
            print(f"[RERANKER] Reranking {len(rerank_input)} candidates...")

            reranked_texts = self._score_with_reranker(search_query, rerank_input)
            score_map = {t: s for t, s in above}

            above = [(t, score_map.get(t, 0.0)) for t in reranked_texts]
            above = above[:k_docs]

            try:
                pairs = [f"{search_query} {doc}" for doc in rerank_input]
                result = self.reranker.create_embedding(pairs)
                reranker_scores = [float(np.array(item["embedding"])[0]) for item in result["data"]]
                reranker_scores = [
                    reranker_scores[i]
                    for i in sorted(
                        range(len(reranker_scores)),
                        key=lambda i: reranker_scores[i],
                        reverse=True,
                    )
                ]
                if reranker_scores:
                    reranker_scores = reranker_scores[:k_docs]
            except Exception as e:
                print(f"[RERANKER SCORE ERROR] {e}")
                reranker_scores = None
        else:
            above = above[:k_docs]

        relevant = []
        valid_scores = []
        bm25_hits = 0

        for text, score in above:
            doc = self.doc_mapping.get(text)
            if doc is None:
                continue
            relevant.append((text, doc))
            valid_scores.append(score)
            if text in bm25_score_map and bm25_score_map[text] > 0:
                bm25_hits += 1

        confidence = self._calculate_confidence(
            fused_scores=valid_scores,
            k_docs=k_docs,
            best_dense_score=best_raw_score,
            bm25_hits=bm25_hits,
            reranker_scores=reranker_scores,
        )

        context = ""
        for i, (_, doc) in enumerate(relevant, 1):
            source = doc.metadata.get("source", "Unknown")
            context += (
                f"\n[مدرک {i}]"
                f"\nمنبع: {source}"
                f"\nمحتوا:\n{doc.page_content.strip()}\n"
            )

        return context, confidence

    def retrieve_and_build_context(self, search_query, k_docs=config.RETRIEVAL_K_DOCS):
        """
        Run the retrieval pipeline synchronously and return formatted context.

        Args:
            search_query: Query string to use for retrieval.
            k_docs: Number of documents to include in the final context block.

        Returns:
            A tuple containing the assembled context string and the confidence score.
        """
        if not search_query or not search_query.strip():
            return "", 0

        if self.use_reranker:
            oversample_k = max(self.reranker_candidate_count, k_docs * 2)
        else:
            oversample_k = k_docs * 2

        dense_texts, docs_and_scores, best_raw_score = self._run_faiss_search(
            search_query, oversample_k
        )

        if self.use_bm25 and self.bm25 is not None:
            sparse_texts, _ = self._run_bm25_search(search_query, oversample_k)
        else:
            sparse_texts = []

        return self._process_retrieval_results(
            search_query,
            dense_texts,
            docs_and_scores,
            best_raw_score,
            sparse_texts,
            k_docs,
            oversample_k,
        )

    async def aretrieve_and_build_context(self, search_query, k_docs=config.RETRIEVAL_K_DOCS):
        """
        Run the retrieval pipeline asynchronously for use in the chat loop.

        Args:
            search_query: Query string to use for retrieval.
            k_docs: Number of documents to include in the final context block.

        Returns:
            A tuple containing the assembled context string and the confidence score.

        Notes:
            Dense FAISS and sparse BM25 retrieval are executed in parallel through a
            thread pool so that the overall chat response remains responsive.
        """
        if not search_query or not search_query.strip():
            return "", 0

        if self.use_reranker:
            oversample_k = max(self.reranker_candidate_count, k_docs * 2)
        else:
            oversample_k = k_docs * 2

        loop = asyncio.get_running_loop()

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            faiss_task = loop.run_in_executor(
                executor, self._run_faiss_search, search_query, oversample_k
            )

            if self.use_bm25 and self.bm25 is not None:
                bm25_task = loop.run_in_executor(
                    executor, self._run_bm25_search, search_query, oversample_k
                )
            else:
                bm25_task = asyncio.sleep(0)

            dense_result, sparse_result = await asyncio.gather(faiss_task, bm25_task)

        if not self.use_bm25 or self.bm25 is None:
            sparse_result = ([], {})

        dense_texts, docs_and_scores, best_raw_score = dense_result
        sparse_texts, _ = sparse_result

        return self._process_retrieval_results(
            search_query,
            dense_texts,
            docs_and_scores,
            best_raw_score,
            sparse_texts,
            k_docs,
            oversample_k,
        )