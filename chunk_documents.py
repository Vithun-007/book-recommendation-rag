import pandas as pd

CHUNK_SIZE = 40
CHUNK_OVERLAP = 10


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap  
    return chunks


df = pd.read_csv("data/books.csv")
title_col = next((c for c in ["title", "Book", "name"] if c in df.columns), df.columns[0])
desc_col = next((c for c in ["description", "desc", "summary"] if c in df.columns), df.columns[-1])

rows = []
n_multi_chunk_books = 0

for _, row in df.iterrows():
    title = str(row[title_col])
    description = str(row[desc_col])
    pieces = chunk_text(description)

    if len(pieces) > 1:
        n_multi_chunk_books += 1

    for i, piece in enumerate(pieces):
        rows.append({"book_title": title, "chunk_id": i, "chunk_text": piece})

chunks_df = pd.DataFrame(rows)
chunks_df.to_csv("data/chunks.csv", index=False)

print(f"Read {len(df)} books.")
print(f"Produced {len(chunks_df)} chunks total.")
print(f"{n_multi_chunk_books} books were long enough to be split into multiple chunks.")