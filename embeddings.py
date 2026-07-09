try:
    from sentence_transformers import SentenceTransformer
except ModuleNotFoundError as e:
    raise ImportError(
        "sentence-transformers is required. Install it with: "
        "pip install sentence-transformers"
    ) from e

try:
    import numpy as np
    from numpy import ndarray
except ModuleNotFoundError as e:
    raise ImportError(
        "numpy is required. Install it with: pip install numpy"
    ) from e

from typing import List


class EmbeddingManager:
    """
    Wraps a SentenceTransformer model to generate dense vector embeddings.

    Default Model
    -------------
    - ``all-MiniLM-L6-v2`` : 384-dim, fast and accurate (good default for RAG)

    Usage
    -----
    >>> mgr = EmbeddingManager()
    >>> vecs = mgr.embed(["hello world", "foo bar"])
    >>> vecs.shape
    (2, 384)
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.model: SentenceTransformer | None = None
        self._load_model()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Download (first run) and load the SentenceTransformer model."""
        try:
            self.model = SentenceTransformer(self.model_name)
        except Exception as e:
            print(f"Error loading model '{self.model_name}': {e}")
            raise

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def embedding_dim(self) -> int:
        """Return the output vector dimension of the loaded model."""
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        return self.model.get_embedding_dimension()

    def embed(self, texts: List[str], show_progress: bool = False) -> ndarray:
        """
        Encode a list of strings into a 2-D numpy array of embeddings.

        Parameters
        ----------
        texts         : list of plain-text strings to encode
        show_progress : show a tqdm progress bar (useful for large batches)

        Returns
        -------
        np.ndarray of shape (len(texts), embedding_dim)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        return self.model.encode(texts, show_progress_bar=show_progress)

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        dim = self.embedding_dim if self.model else "?"
        return f"EmbeddingManager(model={self.model_name!r}, dim={dim})"


# ----------------------------------------------------------------------
# Quick smoke-test  (run: python embeddings.py)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    sample_texts = [
        "Retrieval-Augmented Generation combines retrieval with generation.",
        "Dense embeddings map text into a high-dimensional vector space.",
        "Cosine similarity measures the angle between two vectors.",
    ]

    mgr = EmbeddingManager()
    print(mgr)

    vecs = mgr.embed(sample_texts, show_progress=True)

    print(f"\nTexts encoded : {len(sample_texts)}")
    print(f"Embedding dim : {vecs.shape[1]}")
    print(f"Array shape   : {vecs.shape}")
    print()
    for i, (text, vec) in enumerate(zip(sample_texts, vecs)):
        print(f"--- Text {i} ---")
        print(f"  {text!r}")
        print(f"  vector[:5] = {vec[:5].tolist()}")
        print()