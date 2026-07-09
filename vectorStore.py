import os
import uuid
from typing import Any, Dict, List, Tuple

try:
    import numpy as np
    from numpy import ndarray
except ModuleNotFoundError as e:
    raise ImportError("numpy is required. Install it with: pip install numpy") from e

try:
    import chromadb
    from chromadb.config import Settings
except ModuleNotFoundError as e:
    raise ImportError(
        "chromadb is required. Install it with: pip install chromadb"
    ) from e

try:
    from sklearn.metrics.pairwise import cosine_similarity
except ModuleNotFoundError:
    cosine_similarity = None   # optional; only needed for query_by_vector


class VectorStore:
    """
    Persistent ChromaDB-backed vector store for document embeddings.

    Responsibilities
    ----------------
    - Create / reopen a named ChromaDB collection stored on disk.
    - Add LangChain-style Document objects together with their embeddings.
    - Query the store by a raw embedding vector (nearest-neighbour search).

    Usage
    -----
    >>> vs = VectorStore(collection_name="my_docs", persist_directory="data/vectorstore")
    >>> vs.add_documents(chunks, embeddings)
    >>> results = vs.query(query_vec, n_results=5)
    """

    DEFAULT_COLLECTION = "rag_documents"
    DEFAULT_PERSIST_DIR = "data/vectorstore"

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION,
        persist_directory: str = DEFAULT_PERSIST_DIR,
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client: chromadb.PersistentClient | None = None
        self.collection = None
        self._initialize_store()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _initialize_store(self) -> None:
        """Create the persist directory, connect the ChromaDB client, and
        get-or-create the target collection."""
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "RAG document embeddings"},
            )
            print(f"VectorStore ready  collection='{self.collection_name}'  "
                  f"path='{self.persist_directory}'")
        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_documents(self, documents: List[Any], embeddings: ndarray) -> None:
        """
        Persist a batch of documents and their embeddings.

        Parameters
        ----------
        documents  : list of LangChain Document objects (must have
                     ``.page_content`` and ``.metadata``)
        embeddings : 2-D numpy array of shape ``(len(documents), dim)``
        """
        if len(documents) != len(embeddings):
            raise ValueError(
                f"documents ({len(documents)}) and embeddings ({len(embeddings)}) "
                "must have the same length."
            )

        ids: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        texts: List[str] = []
        vecs: List[List[float]] = []

        for i, (doc, emb) in enumerate(zip(documents, embeddings)):
            ids.append(str(uuid.uuid4()))

            meta = {k: v for k, v in doc.metadata.items()}  # shallow copy
            meta["doc_index"] = i
            meta["content_length"] = len(doc.page_content)
            metadatas.append(meta)

            texts.append(doc.page_content)
            vecs.append(emb.tolist())

        try:
            self.collection.add(
                ids=ids,
                metadatas=metadatas,
                documents=texts,
                embeddings=vecs,
            )
            print(f"Added {len(ids)} document(s) to '{self.collection_name}'.")
        except Exception as e:
            print(f"Error adding documents: {e}")
            raise

    def query(
        self,
        query_embedding: ndarray,
        n_results: int = 5,
    ) -> Dict[str, Any]:
        """
        Retrieve the top-``n_results`` most similar documents.

        Parameters
        ----------
        query_embedding : 1-D numpy array of shape ``(dim,)``
        n_results       : number of results to return

        Returns
        -------
        ChromaDB result dict with keys: ids, documents, metadatas, distances
        """
        return self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
        )

    @property
    def count(self) -> int:
        """Return the number of documents currently stored in the collection."""
        return self.collection.count()

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"VectorStore(collection={self.collection_name!r}, "
            f"persist_directory={self.persist_directory!r}, "
            f"count={self.count})"
        )


# ----------------------------------------------------------------------
# Quick smoke-test  (run: python vectorStore.py)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    try:
        from langchain_core.documents import Document
    except ModuleNotFoundError:
        from langchain.schema import Document   # type: ignore[no-redef]

    import numpy as np

    # Build a tiny in-memory test store in a temp directory
    vs = VectorStore(collection_name="smoke_test", persist_directory="data/vectorstore_test")
    print(vs)
    print()

    # Fake documents and random 4-dim embeddings
    sample_docs = [
        Document(page_content="RAG combines retrieval with generation.", metadata={"source": "a.txt"}),
        Document(page_content="Dense embeddings live in vector spaces.",  metadata={"source": "b.txt"}),
        Document(page_content="ChromaDB is a lightweight vector database.", metadata={"source": "c.txt"}),
    ]
    rng = np.random.default_rng(42)
    fake_embeddings = rng.random((len(sample_docs), 4)).astype(np.float32)

    vs.add_documents(sample_docs, fake_embeddings)
    print(f"Total stored: {vs.count}")
    print()

    # Query with the first embedding as the probe
    results = vs.query(fake_embeddings[0], n_results=2)
    print("Top-2 results for query[0]:")
    for doc_text, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"  source={meta.get('source')!r}  text={doc_text!r}")
