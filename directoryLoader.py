import os
from pathlib import Path
from typing import List

try:
    from langchain_community.document_loaders import (
        DirectoryLoader,
        TextLoader,
        PyMuPDFLoader,
    )
    from langchain_core.documents import Document
except ModuleNotFoundError:
    # Legacy LangChain < 0.2
    from langchain.document_loaders import (   # type: ignore[no-redef]
        DirectoryLoader,
        TextLoader,
        PyMuPDFLoader,
    )
    from langchain.schema import Document       # type: ignore[no-redef]


class DocumentLoader:
    """
    Loads documents from a directory tree into LangChain Document objects.

    Supported Formats
    -----------------
    - ``"pdf"``  : PDF files via PyMuPDF  (glob: ``**/*.pdf``)
    - ``"txt"``  : Plain-text files       (glob: ``**/*.txt``)

    The loader walks the given root directory recursively and returns a flat
    list of Document objects, each carrying a ``source`` metadata key with
    the original file path.

    Usage
    -----
    >>> loader = DocumentLoader(root_dir="data")
    >>> docs = loader.load(fmt="pdf")
    >>> len(docs)
    42
    """

    SUPPORTED_FORMATS = ("pdf", "txt")

    def __init__(self, root_dir: str = "data"):
        self.root_dir = root_dir

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _pdf_loader(self, directory: str) -> DirectoryLoader:
        return DirectoryLoader(
            directory,
            glob="**/*.pdf",
            loader_cls=PyMuPDFLoader,
            show_progress=False,
        )

    def _txt_loader(self, directory: str) -> DirectoryLoader:
        return DirectoryLoader(
            directory,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=False,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, fmt: str = "pdf") -> List[Document]:
        """
        Load all documents of the given format from ``root_dir/<fmt>/``.

        Parameters
        ----------
        fmt : one of ``"pdf"`` or ``"txt"``

        Returns
        -------
        list of LangChain Document objects
        """
        if fmt not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unknown format '{fmt}'. Choose from: {self.SUPPORTED_FORMATS}"
            )

        target_dir = os.path.join(self.root_dir, fmt)

        if not os.path.isdir(target_dir):
            raise FileNotFoundError(
                f"Directory not found: '{target_dir}'. "
                f"Create it and place your {fmt.upper()} files inside."
            )

        loader = self._pdf_loader(target_dir) if fmt == "pdf" else self._txt_loader(target_dir)
        docs = loader.load()
        return docs

    def load_all(self) -> List[Document]:
        """
        Convenience: load PDFs and TXT files and return them combined.

        Directories that do not exist are silently skipped.
        """
        all_docs: List[Document] = []
        for fmt in self.SUPPORTED_FORMATS:
            target_dir = os.path.join(self.root_dir, fmt)
            if not os.path.isdir(target_dir):
                continue
            loader = self._pdf_loader(target_dir) if fmt == "pdf" else self._txt_loader(target_dir)
            all_docs.extend(loader.load())
        return all_docs

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"DocumentLoader(root_dir={self.root_dir!r}, "
            f"formats={self.SUPPORTED_FORMATS})"
        )


# ----------------------------------------------------------------------
# Quick smoke-test  (run: python directoryLoader.py)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    loader = DocumentLoader(root_dir="data")
    print(loader)
    print()

    for fmt in DocumentLoader.SUPPORTED_FORMATS:
        target = os.path.join(loader.root_dir, fmt)
        if not os.path.isdir(target):
            print(f"[{fmt.upper()}] Directory '{target}' not found – skipping.")
            continue

        docs = loader.load(fmt=fmt)
        print(f"[{fmt.upper()}] Loaded {len(docs)} document(s) from '{target}'")
        for i, doc in enumerate(docs[:3]):          # show first 3
            print(f"  Doc {i}: source={doc.metadata.get('source', '?')!r}  "
                  f"chars={len(doc.page_content)}")
        if len(docs) > 3:
            print(f"  ... and {len(docs) - 3} more")
        print()
