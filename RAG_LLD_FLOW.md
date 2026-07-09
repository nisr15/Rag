# Low-Level Design (LLD): RAG Pipeline Architecture & Flow

This document provides a comprehensive Low-Level Design (LLD) detailing the system architecture, component classes, sequence flow, and data transformations within the Retrieval-Augmented Generation (RAG) pipeline implemented in this repository.

---

## 1. System Overview & Architecture

The RAG pipeline is designed as a modular, local system that ingests document files (PDFs and Text files), splits them into manageable chunks, generates dense vector representations (embeddings), stores/queries them via a persistent vector database, and finally augments a prompt with relevant context to generate answers using a lightweight local Large Language Model (LLM).

```mermaid
graph TD
    A[Data Directory: data/pdf, data/txt] -->|DocumentLoader| B[Raw Documents]
    B -->|TextChunker| C[Document Chunks + Metadata]
    C -->|EmbeddingManager| D[Vector Embeddings]
    D & C -->|VectorStore| E[(ChromaDB Store)]
    
    UserQuery[User Query] -->|EmbeddingManager| QueryEmb[Query Embedding Vector]
    QueryEmb -->|Retriever: Semantic / MMR| E
    E -->|Retrieve Top Matches| RetrieverOut[Relevant Context Chunks]
    RetrieverOut & UserQuery -->|Prompt Orchestration| Generator[Local LLM Pipeline: SmolLM2-135M]
    Generator -->|Generate Response| FinalAnswer[Precise Contextual Response]
```

---

## 2. Component Class Diagrams

The architecture consists of five core class abstractions coordinated by the orchestrator in `main.py`.

### A. DocumentLoader (`directoryLoader.py`)
Responsible for reading directories recursively and parsing document contents.
* **Fields**:
  * `root_dir: str`: Base path for scanning files (typically `"data"`).
  * `SUPPORTED_FORMATS: Tuple[str, ...]`: List of supported formats (currently `("pdf", "txt")`).
* **Methods**:
  * `load(fmt: str) -> List[Document]`: Loads files of a specific format under `root_dir/<fmt>/` using either `PyMuPDFLoader` or `TextLoader`.
  * `load_all() -> List[Document]`: Walks through all formats and merges result lists.

### B. TextChunker (`chunking.py`)
Splits large text structures into smaller chunks with metadata tracking to respect model context window boundaries.
* **Fields**:
  * `strategy: str`: Splitting strategy (options: `"recursive"`, `"character"`, `"token"`).
  * `chunk_size: int`: Character/token count target.
  * `chunk_overlap: int`: Overlap size to preserve contextual continuity.
  * `separator: str`: Custom separator (specifically for character splitting).
* **Methods**:
  * `chunk_documents(documents: List[Document]) -> List[Document]`: Splits documents and injects metadata tracking: `chunk_index`, `source_doc_id`, `total_chunks`.
  * `chunk_texts(texts: List[str], metadata: List[dict]) -> List[Document]`: Convenience wrapper.

### C. EmbeddingManager (`embeddings.py`)
Translates textual content into low-dimensional dense vector spaces.
* **Fields**:
  * `model_name: str`: Defaulting to `"all-MiniLM-L6-v2"` (384 dimensions).
  * `model: SentenceTransformer`: Loaded model instance.
* **Methods**:
  * `embed(texts: List[str], show_progress: bool) -> np.ndarray`: Converts a list of strings into a 2D numpy array of shape `(num_texts, embedding_dim)`.
  * `embedding_dim (property) -> int`: Returns the dimension of the loaded embedding model.

### D. VectorStore (`vectorStore.py`)
Maintains a persistent vector database using ChromaDB.
* **Fields**:
  * `collection_name: str`: Name of the database collection.
  * `persist_directory: str`: Path to the SQLite/ChromaDB state files on disk.
  * `client: PersistentClient`: Active ChromaDB database connection client.
  * `collection: Collection`: Active ChromaDB collection context.
* **Methods**:
  * `add_documents(documents: List[Document], embeddings: np.ndarray) -> None`: Inserts document chunks, metadata keys, and precomputed embeddings into ChromaDB.
  * `query(query_embedding: np.ndarray, n_results: int) -> Dict[str, Any]`: Low-level query wrapper to ChromaDB.

### E. Retriever (`Retriever.py`)
Coordinates similarity searching and information retrieval strategies.
* **Fields**:
  * `vector_store: VectorStore`: Underlying persistent vector storage.
  * `embedding_manager: EmbeddingManager`: Used to embed query strings.
  * `mode: str`: Either `"semantic"` (L2/cosine similarity) or `"mmr"` (Maximal Marginal Relevance).
  * `n_results: int`: Default number of retrieved documents.
  * `mmr_lambda: float`: Balance factor for relevance vs. diversity in MMR.
* **Methods**:
  * `retrieve(query: str, n_results: int) -> List[Dict[str, Any]]`: Resolves matches using the configured mode.
  * `_mmr_search(query_vec: np.ndarray, n: int, fetch_k: int) -> List[Dict[str, Any]]`: Algorithm implementation to query a broader selection set `fetch_k` and greedily select diverse chunks.

---

## 3. Sequence Flow Diagram

The following sequence details how the ingestion (Steps 1–3) and inference (Steps 4–5) are handled.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Main as main.py (Orchestrator)
    participant Loader as DocumentLoader
    participant Chunker as TextChunker
    participant Embedder as EmbeddingManager
    participant DB as VectorStore
    participant Retriever as Retriever
    participant LLM as HuggingFace Pipeline (SmolLM2)

    Note over Main, DB: INGESTION STAGE
    Main->>Loader: load(fmt="pdf")
    Loader-->>Main: List[Document]
    Main->>Chunker: chunk_documents(documents)
    Chunker-->>Main: List[Document] (Chunks)
    Main->>Embedder: embed(chunks.page_content)
    Embedder-->>Main: ndarray (Embeddings)
    Main->>DB: add_documents(chunks, embeddings)
    DB-->>Main: Acknowledged

    Note over Main, LLM: QUERY & RESPONSE STAGE
    User->>Main: Query ("How to build a RAG pipeline?")
    Main->>Retriever: retrieve(query, n_results=1)
    Retriever->>Embedder: embed([query])
    Embedder-->>Retriever: query_vector
    Retriever->>DB: query(query_vector, n_results)
    DB-->>Retriever: raw_chroma_results
    Retriever-->>Main: List[Dict] (Filtered Context)
    
    Main->>LLM: pipeline(Messages: [System Prompt, User Context + Query])
    LLM-->>Main: Generated Text Response
    Main->>User: Display Answer
```

---

## 4. Algorithmic Deep Dives

### A. Semantic Similarity Search
* **Database Backend**: ChromaDB stores vectors and utilizes HNSW (Hierarchical Navigable Small World) graphs to compute Approximate Nearest Neighbors (ANN).
* **Metric**: L2 (Squared Euclidean Distance) or Cosine Similarity depends on ChromaDB collection configurations.

### B. Maximal Marginal Relevance (MMR)
MMR seeks to find the balance between relevance of the document and diversity of the information retrieved, preventing the retrieval of repetitive/redundant document chunks.

The algorithm chooses the next document to retrieve by maximizing the following metric:

$$\text{MMR} = \arg\max_{D_i \in R \setminus S} \left[ \lambda \cdot \text{Sim}_1(D_i, Q) - (1 - \lambda) \cdot \max_{D_j \in S} \text{Sim}_2(D_i, D_j) \right]$$

Where:
* $Q$ is the Query Vector.
* $R$ is the candidate set of retrieved documents ($fetch\_k$).
* $S$ is the set of already selected/retrieved documents.
* $\text{Sim}_1$ and $\text{Sim}_2$ are similarity metrics (cosine similarity is computed in `_mmr_search`).
* $\lambda \in [0, 1]$ represents the trade-off coefficient:
  * $\lambda = 1.0$: Pure semantic search (highest similarity to query).
  * $\lambda = 0.0$: Maximum diversity among selected documents.

---

## 5. Local LLM Generation Details

* **Model**: `HuggingFaceTB/SmolLM2-135M-Instruct`
* **Device**: CPU
* **Framework**: Hugging Face `transformers.pipeline("text-generation")`
* **Instruction Prompting**:
  * **System Role**: `"You are a precise assistant. Answer the user query using ONLY the provided context. Keep your answer concise and direct."`
  * **User Prompt Structure**:
    ```text
    Context:
    {context}

    Query: {query_text}
    ```
