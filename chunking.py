try:
    # LangChain >= 0.2  (text splitters live in their own package)
    from langchain_text_splitters import (
        RecursiveCharacterTextSplitter,
        CharacterTextSplitter,
        TokenTextSplitter,
    )
except ModuleNotFoundError:
    # LangChain < 0.2  (legacy location)
    from langchain.text_splitter import (
        RecursiveCharacterTextSplitter,
        CharacterTextSplitter,
        TokenTextSplitter,
    )
try:
    from langchain_core.documents import Document
except ModuleNotFoundError:
    from langchain.schema import Document

from typing import List


class TextChunker:
    """
    Splits LangChain Document objects into smaller chunks for embedding.

    Strategies
    ----------
    - "recursive"  : Splits on [\\n\\n, \\n, " ", ""] in order (best for RAG, default)
    - "character"  : Splits strictly on a single separator
    - "token"      : Splits by token count (uses tiktoken under the hood)
    """

    STRATEGIES = ("recursive", "character", "token")

    def __init__(
        self,
        strategy: str = "recursive",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separator: str = "\n\n",   # used only for "character" strategy
    ):
        if strategy not in self.STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'. Choose from: {self.STRATEGIES}"
            )

        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator

        self._splitter = self._build_splitter()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_splitter(self):
        if self.strategy == "recursive":
            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", " ", ""],
                length_function=len,
            )
        elif self.strategy == "character":
            return CharacterTextSplitter(
                separator=self.separator,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
            )
        elif self.strategy == "token":
            return TokenTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split a list of LangChain Documents into chunks.

        Each chunk inherits the metadata of its parent document plus two
        extra keys:
            - chunk_index   : position of this chunk within its parent
            - source_doc_id : index of the parent document in the input list
        """
        if not documents:
            return []

        chunks: List[Document] = []

        for doc_idx, doc in enumerate(documents):
            doc_chunks = self._splitter.split_documents([doc])

            for chunk_idx, chunk in enumerate(doc_chunks):
                # Preserve original metadata and annotate with chunk info
                chunk.metadata["chunk_index"] = chunk_idx
                chunk.metadata["source_doc_id"] = doc_idx
                chunk.metadata["total_chunks"] = len(doc_chunks)
                chunks.append(chunk)

        return chunks

    def chunk_texts(self, texts: List[str], metadata: List[dict] = None) -> List[Document]:
        """
        Convenience method: split raw strings and return Documents.

        Parameters
        ----------
        texts    : list of plain text strings
        metadata : optional list of metadata dicts (one per text)
        """
        if metadata is None:
            metadata = [{} for _ in texts]

        if len(texts) != len(metadata):
            raise ValueError("len(texts) must equal len(metadata)")

        documents = [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(texts, metadata)
        ]
        return self.chunk_documents(documents)

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"TextChunker(strategy={self.strategy!r}, "
            f"chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap})"
        )


# ----------------------------------------------------------------------
# Quick smoke-test (run: python chunking.py)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    try:
        from langchain_core.documents import Document
    except ModuleNotFoundError:
        from langchain.schema import Document

    sample_docs = [
        Document(
            page_content=(
                "Retrieval-Augmented Generation (RAG) is a technique that "
                "combines a retrieval system with a generative model.\n\n"
                "The retrieval step fetches relevant context from a knowledge "
                "base, which the generator then conditions on to produce more "
                "accurate and grounded responses.\n\n"
                "This approach reduces hallucinations and keeps the model "
                "up-to-date without expensive retraining."
            ),
            metadata={"source": "sample.pdf", "page": 1},
        )
    ]

    chunker = TextChunker(strategy="recursive", chunk_size=150, chunk_overlap=20)
    chunks = chunker.chunk_documents(sample_docs)

    print(f"Input documents : {len(sample_docs)}")
    print(f"Output chunks   : {len(chunks)}")
    print()
    for i, chunk in enumerate(chunks):
        print(f"--- Chunk {i} (meta: {chunk.metadata}) ---")
        print(chunk.page_content)
        print()
