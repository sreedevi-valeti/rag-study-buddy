"""Step 2 of RAG: take a question, find the most relevant chunks, and let Gemini
answer using ONLY those chunks (so it can't make things up) with citations."""
import json
import sys

import numpy as np

import config
from rag import get_client, embed_texts


def load_index():
    if not config.EMB_FILE.exists():
        raise SystemExit("No index found yet. Build it first with:  python ingest.py")
    embeddings = np.load(config.EMB_FILE)
    chunks = json.loads(config.META_FILE.read_text(encoding="utf-8"))
    return embeddings, chunks


def retrieve(client, question, embeddings, chunks):
    """Find the TOP_K chunks whose meaning is closest to the question."""
    q_vec = embed_texts(client, [question], "RETRIEVAL_QUERY")[0]
    scores = embeddings @ q_vec                 # similarity of the question to every chunk
    top_idx = np.argsort(scores)[::-1][:config.TOP_K]
    return [chunks[i] for i in top_idx]


def build_prompt(question, context_chunks):
    context = "\n\n".join(
        f"[Source: {c['source']}, page {c['page']}]\n{c['text']}"
        for c in context_chunks
    )
    return (
        "You are a study assistant for an AI Agents course. Answer the question using "
        "ONLY the context below. If the answer is not in the context, say you don't know. "
        "Cite your sources inline like (Day_1..., page X).\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\nAnswer:"
    )


def answer(question):
    client = get_client()
    embeddings, chunks = load_index()
    top = retrieve(client, question, embeddings, chunks)
    prompt = build_prompt(question, top)
    resp = client.models.generate_content(model=config.GEN_MODEL, contents=prompt)

    print("\n" + resp.text.strip() + "\n")
    print("--- chunks used ---")
    for c in top:
        print(f"  {c['source']}, page {c['page']}")


def main():
    if len(sys.argv) > 1:
        answer(" ".join(sys.argv[1:]))
        return
    print("Ask about the course papers. Press Ctrl+C to quit.")
    while True:
        try:
            q = input("\nQuestion: ").strip()
            if q:
                answer(q)
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break


if __name__ == "__main__":
    main()
