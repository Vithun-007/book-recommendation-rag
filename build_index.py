import os
import pickle

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

CHECKPOINT_EMBEDDINGS = "data/embed_checkpoint.npy"
CHECKPOINT_PROGRESS = "data/embed_progress.txt"
BATCH_SIZE = 5000  

def get_already_done():
    if os.path.exists(CHECKPOINT_PROGRESS):
        with open(CHECKPOINT_PROGRESS) as f:
            return int(f.read().strip())
    return 0

def save_checkpoint(embeddings_so_far, count_done):
    np.save(CHECKPOINT_EMBEDDINGS, embeddings_so_far)
    with open(CHECKPOINT_PROGRESS, "w") as f:
        f.write(str(count_done))

df = pd.read_csv("data/chunks.csv")
titles = df["book_title"].astype(str).tolist()
chunk_ids = df["chunk_id"].astype(int).tolist()
chunks = df["chunk_text"].astype(str).tolist()
total = len(chunks)

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

done = get_already_done()
if done > 0 and os.path.exists(CHECKPOINT_EMBEDDINGS):
    print(f"Resuming from checkpoint: {done}/{total} chunks already embedded.")
    embeddings_so_far = list(np.load(CHECKPOINT_EMBEDDINGS))
else:
    embeddings_so_far = []

while done < total:
    end = min(done + BATCH_SIZE, total)
    batch = [str(x) for x in chunks[done:end]]
    print(f"Embedding chunks {done}-{end} of {total}...")
    batch_embeddings = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
    embeddings_so_far.extend(batch_embeddings)
    done = end
    save_checkpoint(np.array(embeddings_so_far, dtype="float32"), done)
    print(f"Checkpoint saved: {done}/{total}")

embeddings = np.array(embeddings_so_far, dtype="float32")
dim = embeddings.shape[1]
print(f"\nAll {total} chunks embedded. Building index...")

nlist = min(max(int(np.sqrt(total)), 8), 4096)
quantizer = faiss.IndexFlatIP(dim)
index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)

faiss.omp_set_num_threads(1)

train_size = min(total, max(nlist * 40, 50000))
rng = np.random.default_rng(42)
train_indices = rng.choice(total, size=train_size, replace=False)
train_data = embeddings[train_indices]

print(f"Training index with nlist={nlist} clusters on a sample of {train_size} vectors...")
index.train(train_data)
print("Training complete. Adding all vectors to the index...")
index.add(embeddings)
index.nprobe = 10  

faiss.write_index(index, "data/faiss_index.bin")
with open("data/chunks.pkl", "wb") as f:
    pickle.dump(list(zip(titles, chunk_ids, chunks)), f)

if os.path.exists(CHECKPOINT_EMBEDDINGS):
    os.remove(CHECKPOINT_EMBEDDINGS)
if os.path.exists(CHECKPOINT_PROGRESS):
    os.remove(CHECKPOINT_PROGRESS)

print(f"Saved index with {len(chunks)} vectors (nlist={nlist}, nprobe={index.nprobe}).")