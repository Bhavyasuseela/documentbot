"""
query.py

Core query pipeline: embeds the user's question manually, retrieves the top-k
closest chunks from ChromaDB (using query_embeddings), builds a strictly-grounded
prompt, and calls the Gemini generative model to produce a cited answer.
"""
import google.generativeai as genai
import chromadb

from src.config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    DB_PATH,
    COLLECTION_NAME,
    TOP_K,
    SYSTEM_PROMPT,
    require_api_key,
)

require_api_key()
genai.configure(api_key=GEMINI_API_KEY)


def embed_query(query: str, model_name: str = EMBEDDING_MODEL) -> list[float]:
    """Embeds a single query string using Gemini."""
    response = genai.embed_content(
        model=model_name,
        content=query,
        task_type="retrieval_query"
    )
    return response["embedding"]


def _get_collection(db_path: str = DB_PATH):
    """Returns the ChromaDB collection WITHOUT an embedding function."""
    client = chromadb.PersistentClient(path=db_path)
    try:
        # No embedding_function argument – we'll provide embeddings manually
        return client.get_collection(name=COLLECTION_NAME)
    except Exception as e:
        raise RuntimeError(
            "Could not load the vector database collection. Have you run "
            "'python -m src.ingest' yet? Original error: " + str(e)
        )


# ---------------------------------------------------------------------------
# Step 5: Similarity Search & Retrieval (manual query embedding)
# ---------------------------------------------------------------------------

def retrieve_chunks(user_query: str, k: int = TOP_K, db_path: str = DB_PATH) -> list[dict]:
    """Embeds the query and returns the k closest chunks with their metadata."""
    collection = _get_collection(db_path)
    query_embedding = embed_query(user_query)

    results = collection.query(
        query_embeddings=[query_embedding],   # using precomputed embedding
        n_results=k,
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0] if results.get("distances") else [None] * len(docs)

    return [
        {"text": doc, "metadata": meta, "distance": dist}
        for doc, meta, dist in zip(docs, metas, distances)
    ]


# ---------------------------------------------------------------------------
# Step 6: Prompt Engineering & Answer Generation
# ---------------------------------------------------------------------------

def build_grounded_prompt(user_query: str, retrieved_chunks: list[dict]) -> str:
    """Formats retrieved chunks as labeled context blocks."""
    context_blocks = []
    for chunk in retrieved_chunks:
        source = chunk["metadata"].get("source", "unknown")
        page = chunk["metadata"].get("page", "N/A")
        context_blocks.append(f"[Source: {source}, Page: {page}]\n{chunk['text']}")

    context_text = "\n\n".join(context_blocks)

    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"--- CONTEXT START ---\n{context_text}\n--- CONTEXT END ---\n\n"
        f"Question: {user_query}\n"
        f"Answer (remember to cite sources as (source_file, Page X)):"
    )


def generate_answer(prompt: str) -> str:
    model = genai.GenerativeModel(GENERATION_MODEL)
    response = model.generate_content(prompt)
    return response.text


def query_rag_pipeline(user_query: str, db_path: str = DB_PATH, k: int = TOP_K) -> dict:
    """Searches the database, builds a grounded prompt, and queries the LLM."""
    retrieved_chunks = retrieve_chunks(user_query, k=k, db_path=db_path)

    if not retrieved_chunks:
        return {"answer": "I cannot find the answer in the provided documents.",
                "citations": [], "retrieved_chunks": []}

    prompt = build_grounded_prompt(user_query, retrieved_chunks)
    answer = generate_answer(prompt)

    citations = [
        {"source": c["metadata"].get("source"), "page": c["metadata"].get("page")}
        for c in retrieved_chunks
    ]

    return {"answer": answer, "citations": citations, "retrieved_chunks": retrieved_chunks}