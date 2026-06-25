"""Step 1 of RAG: read every PDF in papers/, split into chunks, embed them,
and save the result as our searchable index. Re-run this whenever you add a PDF."""
import json

import fitz  # PyMuPDF
import numpy as np

import config
from rag import get_client, chunk_text, embed_texts


def load_chunks():
    all_chunks = []
    pdfs = sorted(config.PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {config.PAPERS_DIR}. Drop the course papers there first.")
    for pdf in pdfs:
        doc = fitz.open(pdf)
        for page_num in range(doc.page_count):
            text = doc[page_num].get_text().strip()
            if text:
                all_chunks.extend(chunk_text(text, pdf.name, page_num + 1))
        print(f"  read {pdf.name} ({doc.page_count} pages)")
    return all_chunks


def main():
    client = get_client()
    print("Reading PDFs...")
    chunks = load_chunks()
    print(f"Split into {len(chunks)} chunks. Asking Gemini to embed them...")

    embeddings = embed_texts(client, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")

    config.INDEX_DIR.mkdir(exist_ok=True)
    np.save(config.EMB_FILE, embeddings)
    config.META_FILE.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    print(f"Done. Indexed {len(chunks)} chunks into {config.INDEX_DIR}")
    print("Now ask questions with:  python ask.py \"your question here\"")


if __name__ == "__main__":
    main()
