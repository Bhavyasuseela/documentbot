"""
ingest.py

Pipeline script: reads every supported file in data/, extracts text with
page-level metadata, splits the text into overlapping chunks, embeds the
chunks with Gemini's embedding model, and persists everything to a local
ChromaDB instance on disk.

Run it once (and again any time you add/change files in data/):

    python -m src.ingest
"""
import os
import uuid
import time
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted

from pypdf import PdfReader
from docx import Document
from tqdm import tqdm

import chromadb

from src.config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    DATA_DIR,
    DB_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    COLLECTION_NAME,
    require_api_key,
)

# Configure Gemini once
require_api_key()
genai.configure(api_key=GEMINI_API_KEY)


# ---------------------------------------------------------------------------
# Step 2: Document Ingestion & Text Extraction
# ---------------------------------------------------------------------------

def extract_pdf_pages(file_path: str) -> list[dict]:
    """Extracts text page-by-page from a PDF."""
    extracted_data = []
    file_name = os.path.basename(file_path)
    try:
        reader = PdfReader(file_path)
        for index, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                clean_text = " ".join(text.split())
                extracted_data.append({
                    "text": clean_text,
                    "metadata": {
                        "source": file_name,
                        "page": index + 1,
                    },
                })
    except Exception as e:
        print(f"Error reading PDF {file_name}: {e}")
    return extracted_data


def extract_docx_pages(file_path: str) -> list[dict]:
    """Extracts text from a DOCX file (entire document as one page)."""
    extracted_data = []
    file_name = os.path.basename(file_path)
    try:
        doc = Document(file_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        clean_text = " ".join(paragraphs)
        if clean_text:
            extracted_data.append({
                "text": clean_text,
                "metadata": {"source": file_name, "page": 1},
            })
    except Exception as e:
        print(f"Error reading DOCX {file_name}: {e}")
    return extracted_data


def extract_txt_pages(file_path: str) -> list[dict]:
    """Extracts text from a plain .txt file."""
    extracted_data = []
    file_name = os.path.basename(file_path)
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        clean_text = " ".join(text.split())
        if clean_text:
            extracted_data.append({
                "text": clean_text,
                "metadata": {"source": file_name, "page": 1},
            })
    except Exception as e:
        print(f"Error reading TXT {file_name}: {e}")
    return extracted_data


SUPPORTED_EXTRACTORS = {
    ".pdf": extract_pdf_pages,
    ".docx": extract_docx_pages,
    ".txt": extract_txt_pages,
}


def load_all_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Scans data_dir for supported files and extracts page-level text from each."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    file_names = [
        f for f in sorted(os.listdir(data_dir))
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTRACTORS
    ]

    if not file_names:
        print(f"No supported documents (.pdf, .docx, .txt) found in {data_dir}")

    all_pages = []
    for file_name in tqdm(file_names, desc="Extracting documents"):
        ext = os.path.splitext(file_name)[1].lower()
        extractor = SUPPORTED_EXTRACTORS[ext]
        pages = extractor(os.path.join(data_dir, file_name))
        all_pages.extend(pages)

    return all_pages


# ---------------------------------------------------------------------------
# Step 3: Recursive Text Chunking
# ---------------------------------------------------------------------------

def _recursive_split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively splits text using a hierarchy of separators."""
    if not separators:
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    separator, rest = separators[0], separators[1:]
    pieces = text.split(separator) if separator else list(text)

    final_pieces = []
    for piece in pieces:
        if len(piece) <= chunk_size:
            final_pieces.append(piece)
        else:
            final_pieces.extend(_recursive_split(piece, chunk_size, rest))

    return [p for p in final_pieces if p.strip()]


def recursive_character_split(text: str, chunk_size: int = CHUNK_SIZE,
                                chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Splits text into overlapping chunks, preferring natural boundaries."""
    leaves = _recursive_split(text, chunk_size, ["\n\n", "\n", " "])

    raw_chunks = []
    current = ""
    for leaf in leaves:
        candidate = f"{current} {leaf}".strip() if current else leaf
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                raw_chunks.append(current)
            current = leaf
    if current:
        raw_chunks.append(current)

    if chunk_overlap <= 0 or len(raw_chunks) <= 1:
        return raw_chunks

    overlapped_chunks = [raw_chunks[0]]
    for chunk in raw_chunks[1:]:
        prev_tail = overlapped_chunks[-1][-chunk_overlap:]
        overlapped_chunks.append(f"{prev_tail} {chunk}".strip())
    return overlapped_chunks


def chunk_extracted_pages(pages: list[dict], chunk_size: int = CHUNK_SIZE,
                           chunk_overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Splits page-level documents into smaller, overlapping chunks."""
    chunks = []
    for page in pages:
        text_chunks = recursive_character_split(page["text"], chunk_size, chunk_overlap)
        for i, chunk_text in enumerate(text_chunks):
            chunks.append({
                "text": chunk_text,
                "metadata": {**page["metadata"], "chunk_index": i},
            })
    return chunks


# ---------------------------------------------------------------------------
# Step 4: Persisting the Vector Database (manual embedding with retry)
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str], model_name: str = EMBEDDING_MODEL, max_retries: int = 10) -> list[list[float]]:
    """
    Embeds a list of texts using Gemini's embedding model with automatic retry
    on rate limits (ResourceExhausted). Respects the exact retry_delay returned
    by the API to avoid busy waiting.
    """
    all_embeddings = []
    batch_size = 50   # smaller batches to reduce chance of quota exhaustion
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding chunks"):
        batch = texts[i:i + batch_size]
        retries = 0
        while retries < max_retries:
            try:
                response = genai.embed_content(
                    model=model_name,
                    content=batch,
                    task_type="retrieval_document"
                )
                embeddings = response["embedding"]
                if isinstance(embeddings, list) and len(embeddings) > 0 and isinstance(embeddings[0], list):
                    all_embeddings.extend(embeddings)
                else:
                    all_embeddings.append(embeddings)
                break  # success
            except ResourceExhausted as e:
                # Extract the suggested retry delay from the error metadata
                wait = 10  # fallback
                if hasattr(e, 'retry_delay') and e.retry_delay:
                    wait = e.retry_delay.seconds
                else:
                    # if not provided, use exponential backoff starting at 2s
                    wait = 2 ** retries
                retries += 1
                print(f"Rate limit hit. Waiting {wait}s before retry {retries}/{max_retries}...")
                time.sleep(wait)
                if retries >= max_retries:
                    raise  # re-raise after exhausting retries
            except Exception as e:
                # For other errors, raise immediately
                raise
        # Pause between batches to be safe
        time.sleep(1)
    return all_embeddings


def save_to_vector_db(chunks: list[dict], db_path: str = DB_PATH) -> None:
    """Embeds chunks manually and saves them into ChromaDB."""
    require_api_key()

    ids = [str(uuid.uuid4()) for _ in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    print("Generating embeddings...")
    embeddings = embed_texts(documents)

    client = chromadb.PersistentClient(path=db_path)

    # Delete existing collection if any
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 100
    for i in tqdm(range(0, len(chunks), batch_size), desc="Storing in ChromaDB"):
        collection.add(
            ids=ids[i:i + batch_size],
            documents=documents[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
            embeddings=embeddings[i:i + batch_size],
        )

    print(f"Successfully indexed {len(chunks)} chunks in the vector database at '{db_path}'.")


def run_ingestion() -> None:
    print("Step 1/3: Extracting text from documents in data/ ...")
    pages = load_all_documents()
    print(f"  -> extracted {len(pages)} page(s) of text.")

    print("Step 2/3: Splitting pages into overlapping chunks ...")
    chunks = chunk_extracted_pages(pages)
    print(f"  -> created {len(chunks)} chunk(s).")

    print("Step 3/3: Embedding chunks and saving to ChromaDB ...")
    save_to_vector_db(chunks)


if __name__ == "__main__":
    run_ingestion()