import numpy as np
from directoryLoader import DocumentLoader
from chunking import TextChunker
from embeddings import EmbeddingManager
from vectorStore import VectorStore
from Retriever import Retriever
from transformers import pipeline

def main():
    print("Hello from rag!")
    print("Starting the RAG pipeline...")

    # 1. Document loading
    print("\n1. Loading documents from 'data/pdf'...")
    loader = DocumentLoader(root_dir="data")
    documents = loader.load(fmt="pdf")
    print(f"   Loaded {len(documents)} document(s).")
    for i, doc in enumerate(documents[:2]):
        print(f"   Doc {i}: {doc.metadata.get('source', '?')} | {len(doc.page_content)} chars")
    if len(documents) > 2:
        print(f"   ... and {len(documents) - 2} more")

    # 2. Text splitting
    if documents:
        print("\n2. Splitting documents into chunks...")
        splitter = TextChunker()
        chunks = splitter.chunk_documents(documents)
        print(f"   Created {len(chunks)} chunks.")
        for i, chunk in enumerate(chunks[:2]):
            print(f"   Chunk {i}: {len(chunk.page_content)} chars | {chunk.metadata['source']}")
        if len(chunks) > 2:
            print(f"   ... and {len(chunks) - 2} more")

        # 3. Embedding & vector store
        print("\n3. Creating embeddings & vector store...")
        embedding_manager = EmbeddingManager()
        
        texts = [chunk.page_content for chunk in chunks]
        print(f"   Generating embeddings for {len(texts)} chunks...")
        embeddings = embedding_manager.embed(texts, show_progress=True)

        vs = VectorStore(collection_name="demo_pdf_docs")
        # Clear out any leftover collection to prevent data bloat/mix
        try:
            vs.client.delete_collection("demo_pdf_docs")
            vs.collection = vs.client.get_or_create_collection(
                name="demo_pdf_docs",
                metadata={"description": "RAG document embeddings"},
            )
        except Exception:
            pass

        vs.add_documents(chunks, embeddings)
        print(f"   Vector store now contains {vs.count} documents.")

        print("\nPipeline completed successfully!")
    else:
        print("   No documents loaded, skipping remaining steps.")
        return

    # 4. Query demo (using the vector store we just created)
    query_text = "How to build a RAG pipeline?"
    run_query_demo(vs, embedding_manager, query_text=query_text)

    # 5. Generate response (top match is given as context and response is generated based on it)
    generate_response(vs, embedding_manager, query_text=query_text)


def run_query_demo(vs: VectorStore, embedding_manager: EmbeddingManager, query_text: str, n: int = 3) -> None:
    """
    Simple demo: retrieve top matching documents and print them.
    """
    print("\n" + "="*50)
    print("Query Demo")
    print("="*50)
    print(f"\nQuery: {query_text}")

    retriever = Retriever(vector_store=vs, embedding_manager=embedding_manager, mode="semantic", n_results=n)
    results = retriever.retrieve(query_text)

    print(f"\nTop {n} retrieved documents:")
    if not results:
        print("   No results found.")
        return

    for i, r in enumerate(results):
        print(f"\n  {i+1}. Match (distance={r['distance']:.4f})")
        print(f"     Source: {r['metadata'].get('source', '?')}")
        print(f"     Length: {r['metadata'].get('content_length', '?')} chars")
        print(f"     Text snippet: {r['text'][:120]}...")


def generate_response(vs: VectorStore, embedding_manager: EmbeddingManager, query_text: str) -> None:
    """
    Retrieves the nearest match, passes it as context to a local LLM, and prints the generated response.
    """
    print("\n" + "="*50)
    print("LLM Response Generation")
    print("="*50)
    
    # 1. Retrieve the single most relevant document chunk
    retriever = Retriever(vector_store=vs, embedding_manager=embedding_manager, mode="semantic", n_results=1)
    results = retriever.retrieve(query_text)
    
    if not results:
        print("No matching context found in vector store to generate a response.")
        return
        
    top_match = results[0]
    context = top_match["text"]
    
    print(f"\nTop Match Context (from {top_match['metadata'].get('source', '?')}):")
    print("-" * 60)
    print(context)
    print("-" * 60)
    
    # 2. Load the local model and generate response
    print("\nLoading local LLM pipeline (SmolLM2-135M-Instruct)...")
    pipe = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-135M-Instruct", device="cpu")
    
    system_prompt = (
        "You are a precise assistant. Answer the user query using ONLY the provided context. "
        "Keep your answer concise and direct."
    )
    user_prompt = f"Context:\n{context}\n\nQuery: {query_text}"
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    print("Generating response based on context...")
    res = pipe(messages, max_new_tokens=100)
    
    try:
        generated_text = res[0]["generated_text"]
        if isinstance(generated_text, list):
            response = generated_text[-1]["content"]
        else:
            response = generated_text
    except Exception as e:
        response = str(res)
        
    print("\n=== LLM Response ===")
    print(response.strip())
    print("====================\n")


if __name__ == "__main__":
    main()
