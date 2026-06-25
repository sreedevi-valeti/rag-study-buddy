"""Core RAG building blocks: connect to Gemini, chunk text, make embeddings,
and (in numpy) do the similarity search that a "vector database" does for you."""
import re
import time

import numpy as np
from google import genai
from google.genai import types

import config


def get_client():
    if not config.GEMINI_API_KEY:
        raise SystemExit(
            "No GEMINI_API_KEY found.\n"
            "1) Get a free key at https://aistudio.google.com/apikey\n"
            "2) Copy .env.example to .env and paste the key into it."
        )
    return genai.Client(api_key=config.GEMINI_API_KEY)


def chunk_text(text, source, page):
    """Slice one page of text into overlapping chunks, tagged with where they came from."""
    chunks = []
    step = config.CHUNK_SIZE - config.CHUNK_OVERLAP
    for start in range(0, len(text), step):
        piece = text[start:start + config.CHUNK_SIZE].strip()
        if len(piece) > 50:  # ignore tiny leftover fragments
            chunks.append({"text": piece, "source": source, "page": page})
    return chunks


def embed_texts(client, texts, task_type):
    """Turn a list of strings into a matrix of vectors.

    task_type tells Gemini the intent: "RETRIEVAL_DOCUMENT" when indexing the
    papers, "RETRIEVAL_QUERY" when embedding a user's question. Matching these
    up makes search noticeably better.
    """
    vectors = []
    batch_size = 20
    total = len(texts)
    # The free tier allows ~100 embeddings per minute. Pace batches to stay under it.
    pause = batch_size * 60.0 / 90.0
    for i in range(0, total, batch_size):
        batch = texts[i:i + batch_size]
        for attempt in range(8):
            try:
                resp = client.models.embed_content(
                    model=config.EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=config.EMBED_DIM,
                    ),
                )
                vectors.extend(e.values for e in resp.embeddings)
                print(f"    embedded {min(i + batch_size, total)}/{total}")
                break
            except Exception as exc:  # almost always a temporary rate-limit (HTTP 429)
                msg = str(exc)
                hint = re.search(r"retry in ([0-9.]+)s", msg) or re.search(r"retryDelay': '([0-9]+)s'", msg)
                wait = (float(hint.group(1)) + 2) if hint else 2 ** attempt
                print(f"    rate-limited, waiting {wait:.0f}s...")
                time.sleep(wait)
        else:
            raise SystemExit("Embedding failed after several retries. Try again in a minute.")
        if i + batch_size < total:
            time.sleep(pause)  # gentle pacing between batches

    arr = np.array(vectors, dtype="float32")
    # Normalise each vector to length 1. Then "cosine similarity" (how aligned two
    # vectors are) becomes a simple dot product, which numpy does very fast.
    arr = arr / np.linalg.norm(arr, axis=1, keepdims=True)
    return arr
