"""
config.py

Central place for all configuration constants used across the
ingestion and query pipelines. Keeping these in one file means you only
need to change a value (e.g. chunk size, top-k) in a single location.
"""
import os
from dotenv import load_dotenv

load_dotenv()  # reads variables from a local .env file into the environment

# --- API Configuration -----------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  # ← FIXED: read from env variable

# --- Model Configuration ----------------------------------------------------
EMBEDDING_MODEL = "models/gemini-embedding-001"   # or "models/gemini-embedding-2" for better quality
GENERATION_MODEL = "models/gemini-2.5-flash"      # or "models/gemini-2.5-pro"

# --- Paths -------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(BASE_DIR, "db")

# --- Chunking Configuration ---------------------------------------------------
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 200    # characters of overlap between consecutive chunks

# --- Retrieval Configuration ---------------------------------------------------
TOP_K = 4
COLLECTION_NAME = "document_knowledge_base"

# --- Prompt Configuration ---------------------------------------------------
SYSTEM_PROMPT = (
    "You are a precise document Q&A assistant. Use ONLY the provided context "
    "to answer the user's question. If the answer cannot be found in the "
    "context, say 'I cannot find the answer in the provided documents.' "
    "Do not use your own outside knowledge to answer. Whenever you state a "
    "fact, cite the source file and page it came from, in the form "
    "(source_file, Page X)."
)


def require_api_key():
    """Raises a clear error if no Gemini API key is configured."""
    if not GEMINI_API_KEY:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Create a .env file in the project "
            "root (copy .env.example) and add your Gemini API key."
        )