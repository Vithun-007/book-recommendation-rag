import os

import pandas as pd
from datasets import load_dataset

N_BOOKS = 100000  # scaled up from 5,000 - full dataset is ~2.3M books total

os.makedirs("data", exist_ok=True)

print("Downloading a slice of the book descriptions dataset...")
dataset = load_dataset("booksouls/goodreads-book-descriptions", split="train", streaming=True)

rows = []
for i, row in enumerate(dataset):
    if i >= N_BOOKS:
        break
    rows.append(row)

df = pd.DataFrame(rows)
print("Columns available:", list(df.columns))
print(df.head())

# drop anything with missing/blank fields, no point keeping rows with no text
df = df.dropna(subset=["description"]) if "description" in df.columns else df
df = df[df.astype(str).apply(lambda col: col.str.strip().ne("")).all(axis=1)]

df.to_csv("data/books.csv", index=False)
print(f"Saved {len(df)} books to data/books.csv")