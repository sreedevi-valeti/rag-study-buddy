"""All tunable settings in one place. Change values here, not in the other files."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads your .env file so the API key is available

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

# --- Models (free tier on https://aistudio.google.com) ---
EMBED_MODEL = "gemini-embedding-001"   # turns text into vectors
GEN_MODEL = "gemini-2.5-flash"         # writes the final answer

# Embedding size. The model can output up to 3072 numbers per chunk, but 768
# is plenty for good search and keeps the index small and fast.
EMBED_DIM = 768

# --- How we split documents ---
CHUNK_SIZE = 1200      # characters per chunk (~1 paragraph or two)
CHUNK_OVERLAP = 200    # characters shared with the next chunk so we don't cut ideas in half

# How many chunks to pull in when answering a question
TOP_K = 5

# --- Paths (don't usually need to change these) ---
ROOT = Path(__file__).parent
PAPERS_DIR = ROOT / "papers"
INDEX_DIR = ROOT / "index"
EMB_FILE = INDEX_DIR / "embeddings.npy"
META_FILE = INDEX_DIR / "chunks.json"
