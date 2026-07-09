try:
    import numpy as np
    from numpy import ndarray
except ModuleNotFoundError as e:
    raise ImportError(
        "numpy is required. Install it with: pip install numpy"
    ) from e

from typing import Any, Dict, List

from embeddings import EmbeddingManager
from vectorStore import VectorStore


class Retriever:
    """
    Semantic retriever that converts a query string into an embedding and
    fetches the most relevant document chunks from a VectorStore.

    Retrieval Modes
    ---------------
    - ``"semantic"`` : encode the query with EmbeddingManager, then do
                       nearest-neighbour search in ChromaDB (default)
    - ``"mmr"``      : Maximal Marginal Relevance – diversifies results by
                       penalising chunks that are too similar to each other

    Usage
    -----
    >>> retriever = Retriever(vector_store=vs, embedding_manager=mgr)
    >>> results = retriever.retrieve("What is RAG?", n_results=3)
    >>> for r in results:
    ...     print(r["text"])
    """

    MODES = ("semantic", "mmr")
    DEFAULT_N_RESULTS  = 5
    DEFAULT_MMR_LAMBDA = 0.5   # balance relevance vs. diversity (0 = max diversity)

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_manager: EmbeddingManager,
        mode: str = "semantic",
        n_results: int = DEFAULT_N_RESULTS,
        mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    ):
        if mode not in self.MODES:
            raise ValueError(
                f"Unknown mode '{mode}'. Choose from: {self.MODES}"
            )

        self.vector_store      = vector_store
        self.embedding_manager = embedding_manager
        self.mode              = mode
        self.n_results         = n_results
        self.mmr_lambda        = mmr_lambda

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _embed_query(self, query: str) -> ndarray:
        """Encode a single query string into a 1-D embedding vector."""
        vecs = self.embedding_manager.embed([query])   # shape (1, dim)
        return vecs[0]

    def _semantic_search(
        self, query_vec: ndarray, n: int
    ) -> List[Dict[str, Any]]:
        """Run a plain nearest-neighbour search and return parsed results."""
        raw = self.vector_store.query(query_vec, n_results=n)
        return self._parse_chroma_results(raw)

    def _mmr_search(
        self, query_vec: ndarray, n: int, fetch_k: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Maximal Marginal Relevance retrieval.

        Fetch ``fetch_k`` candidates first, then greedily select ``n`` items
        that balance relevance to the query and diversity among selections.

        Parameters
        ----------
        query_vec : 1-D query embedding
        n         : number of final results to return
        fetch_k   : candidate pool size (should be > n)
        """
        fetch_k = max(fetch_k, n)
        raw      = self.vector_store.query(query_vec, n_results=fetch_k)
        candidates = self._parse_chroma_results(raw)

        if not candidates:
            return []

        # Re-embed candidate texts; ChromaDB does not return embeddings by default
        cand_texts = [c["text"] for c in candidates]
        cand_vecs  = self.embedding_manager.embed(cand_texts).astype(np.float32)
        q          = query_vec.reshape(1, -1).astype(np.float32)

        selected_idx: List[int] = []
        remaining    = list(range(len(candidates)))

        for _ in range(min(n, len(candidates))):
            # Relevance score: cosine similarity to query
            rel_scores = (cand_vecs[remaining] @ q.T).flatten()
            rel_scores /= (
                np.linalg.norm(cand_vecs[remaining], axis=1) * np.linalg.norm(q) + 1e-10
            )

            if not selected_idx:
                mmr_scores = rel_scores
            else:
                # Diversity penalty: max cosine sim to already-selected items
                sel_vecs = cand_vecs[selected_idx]
                div_scores = (cand_vecs[remaining] @ sel_vecs.T) / (
                    np.linalg.norm(cand_vecs[remaining], axis=1, keepdims=True)
                    * np.linalg.norm(sel_vecs, axis=1, keepdims=True).T
                    + 1e-10
                )
                max_div = div_scores.max(axis=1)
                mmr_scores = self.mmr_lambda * rel_scores - (1 - self.mmr_lambda) * max_div

            best = remaining[int(np.argmax(mmr_scores))]
            selected_idx.append(best)
            remaining.remove(best)

        return [candidates[i] for i in selected_idx]

    @staticmethod
    def _parse_chroma_results(raw: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Convert a raw ChromaDB query result into a clean list of dicts.

        Each dict has keys: ``id``, ``text``, ``metadata``, ``distance``,
        ``embedding`` (may be ``None`` if not returned by ChromaDB).
        """
        results: List[Dict[str, Any]] = []
        ids        = raw.get("ids",        [[]])[0]
        texts      = raw.get("documents",  [[]])[0]
        metadatas  = raw.get("metadatas",  [[]])[0]
        distances  = raw.get("distances",  [[]])[0]
        raw_embs   = raw.get("embeddings") or []
        embeddings = raw_embs[0] if raw_embs else [None] * len(ids)

        for doc_id, text, meta, dist, emb in zip(
            ids, texts, metadatas, distances, embeddings
        ):
            results.append(
                {
                    "id":        doc_id,
                    "text":      text,
                    "metadata":  meta,
                    "distance":  dist,
                    "embedding": np.array(emb, dtype=np.float32) if emb is not None else None,
                }
            )
        return results

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        n_results: int | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the most relevant document chunks for a query string.

        Parameters
        ----------
        query     : plain-text query
        n_results : number of results to return (overrides instance default)

        Returns
        -------
        List of dicts, each containing:
            - ``id``       : ChromaDB document ID
            - ``text``     : chunk text content
            - ``metadata`` : original document metadata dict
            - ``distance`` : L2 / cosine distance from the query embedding
            - ``embedding``: candidate embedding vector (may be ``None``)
        """
        n = n_results if n_results is not None else self.n_results
        query_vec = self._embed_query(query)

        if self.mode == "semantic":
            return self._semantic_search(query_vec, n)
        else:  # mmr
            return self._mmr_search(query_vec, n)

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Retriever(mode={self.mode!r}, "
            f"n_results={self.n_results}, "
            f"mmr_lambda={self.mmr_lambda}, "
            f"store={self.vector_store.collection_name!r})"
        )


# ----------------------------------------------------------------------
# Quick smoke-test  (run: python Retriever.py)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    try:
        from langchain_core.documents import Document
    except ModuleNotFoundError:
        from langchain.schema import Document  # type: ignore[no-redef]

    # ── 1. Build a tiny in-memory store with fake embeddings ──────────
    rng = np.random.default_rng(0)
    DIM = 384   # match all-MiniLM-L6-v2 dimension

    sample_docs = [
        Document(
            page_content="RAG combines retrieval with language model generation.",
            metadata={"source": "rag_intro.txt"},
        ),
        Document(
            page_content="ChromaDB is a lightweight, embeddable vector database.",
            metadata={"source": "chroma_docs.txt"},
        ),
        Document(
            page_content="Dense embeddings represent text as high-dimensional vectors.",
            metadata={"source": "embeddings_guide.txt"},
        ),
        Document(
            page_content="Cosine similarity measures the angle between two vectors.",
            metadata={"source": "math_notes.txt"},
        ),
        Document(
            page_content="Maximal Marginal Relevance balances relevance and diversity.",
            metadata={"source": "mmr_paper.txt"},
        ),
    ]

    fake_embeddings = rng.random((len(sample_docs), DIM)).astype(np.float32)

    vs = VectorStore(
        collection_name="smoke_retriever",
        persist_directory="data/vectorstore_smoke",
    )
    # Delete any leftover data from previous runs so count stays predictable
    try:
        vs.client.delete_collection("smoke_retriever")
        vs.collection = vs.client.get_or_create_collection(
            name="smoke_retriever",
            metadata={"description": "RAG document embeddings"},
        )
    except Exception:
        pass
    vs.add_documents(sample_docs, fake_embeddings)
    print(f"Store ready — {vs.count} document(s)\n")

    # ── 2. Build EmbeddingManager and Retriever ────────────────────────
    mgr = EmbeddingManager()
    print(mgr)
    print()

    for mode in Retriever.MODES:
        retriever = Retriever(
            vector_store=vs,
            embedding_manager=mgr,
            mode=mode,
            n_results=3,
        )
        print(retriever)

        results = retriever.retrieve("What is retrieval-augmented generation?")

        print(f"  Results ({mode}):")
        for i, r in enumerate(results):
            print(f"    [{i}] dist={r['distance']:.4f}  "
                  f"source={r['metadata'].get('source')!r}")
            print(f"         {r['text']!r}")
        print()
