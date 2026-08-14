# Book Recommendation Assistant

A simple RAG project. Dataset: [`booksouls/goodreads-book-descriptions`](https://huggingface.co/datasets/booksouls/goodreads-book-descriptions)
— real Goodreads book titles + descriptions, used as our "library."

## The idea in one sentence

You describe what you want to read → the app finds real books whose
descriptions match → an AI model recommends one, using only what it found.

## How it works

1. **The library**: `data_prep.py` downloads 5,000 book title + description pairs.
2. **Chunking**: `chunk_documents.py` splits each description into smaller
   pieces (chunks) of ~40 words with overlap. Most short blurbs stay as a
   single chunk; longer descriptions get split into several. This mirrors
   what you'd do with much longer documents (like the original rulebook
   project), where chunking is essential rather than optional.
3. **The index**: `build_index.py` turns every chunk into a vector
   fingerprint and builds a FAISS search index — pure search, no AI yet.
4. **The app**: `app.py` — describe what you want, see the matching chunks
   (and which book they came from), then see the AI's recommendation
   grounded in that exact text.

## Setup

```bash
pip install -r requirements.txt
python data_prep.py         # step 1: get the data
python chunk_documents.py   # step 2: split descriptions into chunks
python build_index.py       # step 3: build the search index
streamlit run app.py         # step 4: run the app
```

First run downloads two small models (~90MB embedding model, ~250MB flan-t5-base).
After that, everything runs offline — no API keys needed.

## Try asking things like

- "Something like Harry Potter but darker"
- "A quick beach read, nothing too heavy"
- "A mystery novel set in a small town"
- "What is [some book from your dataset] about?"

## Understanding chunking specifically

- **Interactive tool**: run `streamlit run chunking_playground.py` — pick a
  book, drag the chunk size / overlap sliders, and watch the text split live.
  Then type a specific query (e.g. "a thief helping someone") and compare the
  similarity score of the whole description vs. each individual chunk. This
  is the fastest way to *see* why chunking helps, using real numbers instead
  of just an explanation.
- Open `data/chunks.csv` after running `chunk_documents.py` and look for a
  book with `chunk_id` values of 0, 1, 2... — that book's description was
  long enough to get split. Compare it against a book that only has `chunk_id 0`.
- Try lowering `CHUNK_SIZE` in `chunk_documents.py` to something small (e.g. 15
  words) and re-run steps 2-3. You'll see far more books get split, and
  retrieval may start returning chunks that feel "incomplete" on their own -
  this is the real tradeoff chunk size controls: smaller chunks are more
  precise to search, but can lose context if cut too aggressively.

## Things to try once it's working

- Turn off "Show matched books" and compare — notice how much harder it is
  to trust the recommendation without seeing the source.
- Increase `TOP_K` in `app.py` and see if recommendations get better or
  just more repetitive.
- Ask about a very obscure/made-up book title and see how the app handles
  "I couldn't find anything close" situations.
