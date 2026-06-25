# RAG Study Buddy 🎓

A Retrieval-Augmented Generation (RAG) system that answers questions about the
**5-Day AI Agents Intensive (Google × Kaggle)** course white papers — with
citations, so it can't make things up.

Built as a hands-on way to *learn* how RAG works, line by line.

---

## What is RAG, really?

A language model like Gemini only knows what it saw during training. It has never
read your course PDFs. **RAG gives it the right pages to read at answer time.**

The flow:

```
            INGEST (run once per new PDF)                    ASK (every question)
  ┌─────────────────────────────────────────┐      ┌──────────────────────────────────┐
  │ PDF → text → chunks → embeddings → index │      │ question → embedding → find top 5 │
  │                                          │      │ chunks → Gemini answers from them │
  └─────────────────────────────────────────┘      └──────────────────────────────────┘
```

Key idea: an **embedding** is a list of numbers that captures the *meaning* of a
piece of text. Two texts about the same idea get similar numbers. So to find
relevant pages, we embed the question and look for the chunks whose numbers are
closest. That "closeness" is **cosine similarity** — and a vector database is, at
its heart, just storage + this similarity search. Here we do it in ~3 lines of
numpy so you can see there's no magic.

---

## Setup (5 minutes)

1. **Get a free Gemini API key** → https://aistudio.google.com/apikey
2. **Add your key:** copy `.env.example` to `.env` and paste the key in.
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Drop the course PDFs** into the `papers/` folder (Day 1 is already there).

## Run it

```bash
python ingest.py                       # build the index (re-run when you add PDFs)
python ask.py "What is vibe coding?"   # ask a one-off question
python ask.py                          # or chat interactively
```

Example:
```
$ python ask.py "What is context engineering and why does it matter?"

Context engineering is the practice of deliberately assembling the information a
model sees... (Day_1..., page 15)

--- chunks used ---
  Day_1_The_New_SDLC_with_Vibe_Coding.pdf, page 15
  ...
```

---

## How each file works

| File | Job |
|------|-----|
| `config.py` | Every setting (models, chunk size, how many chunks to retrieve). Start here. |
| `rag.py` | The core: connect to Gemini, split text into chunks, make embeddings, normalise them. |
| `ingest.py` | Reads PDFs → chunks → embeddings → saves `index/`. |
| `ask.py` | Embeds your question → finds closest chunks → Gemini answers using only those. |

Things worth understanding (all tweakable in `config.py`):
- **Chunk size & overlap** — too big and search gets fuzzy; too small and ideas get cut. 1200 chars with 200 overlap is a sane default.
- **TOP_K** — how many chunks to feed the model. More context isn't always better.
- **task_type** — we tell Gemini `RETRIEVAL_DOCUMENT` when indexing and `RETRIEVAL_QUERY` when searching. Matching these improves results.

---

## Where this goes next (your learning roadmap)

This is **Day 3 of the course (memory & context)** in miniature. Natural upgrades:

1. **A web UI** — wrap `ask.py` in a Streamlit chat app (great portfolio screenshot).
2. **A real vector database** — swap the numpy index for ChromaDB, then for
   Vertex AI Vector Search on Google Cloud (uses your $300 credits).
3. **Make it an *agent*** — give it tools (web search, a calculator) so it does
   more than answer from PDFs. That's Day 2 of the course.
4. **Add evals** — measure answer quality automatically. That's Day 4.
5. **Deploy** — put it on Cloud Run as a live URL. That's Day 5.

Each step maps to a course day, so the project grows *with* your learning.
