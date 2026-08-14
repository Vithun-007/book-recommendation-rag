import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="Chunking Playground", page_icon="✂️")


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data
def load_books():
    df = pd.read_csv("data/books.csv")
    title_col = next((c for c in ["title", "Book", "name"] if c in df.columns), df.columns[0])
    desc_col = next((c for c in ["description", "desc", "summary"] if c in df.columns), df.columns[-1])
    df = df[[title_col, desc_col]].rename(columns={title_col: "title", desc_col: "description"})
    df["word_count"] = df["description"].astype(str).str.split().apply(len)
    return df.sort_values("word_count", ascending=False)


def chunk_text(text, chunk_size, overlap):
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


model = load_model()
books_df = load_books()

st.title("✂️ Chunking Playground")
st.caption(
    "See how chunk size affects both the text splits themselves and how well "
    "they match a search query, compared to embedding the whole description at once."
)

source = st.radio("Text source", ["Pick a book from the dataset", "Paste my own text"], horizontal=True)

if source == "Pick a book from the dataset":
    st.caption("Sorted longest-first, so chunking actually has something to do.")
    titles = books_df["title"].tolist()
    chosen_title = st.selectbox("Book", titles)
    text = books_df[books_df["title"] == chosen_title]["description"].iloc[0]
else:
    text = st.text_area("Paste a description or paragraph:", height=150)

st.write(f"**Word count:** {len(text.split()) if text else 0}")

col1, col2 = st.columns(2)
with col1:
    chunk_size = st.slider("Chunk size (words)", min_value=10, max_value=150, value=40, step=5)
with col2:
    overlap = st.slider("Overlap (words)", min_value=0, max_value=chunk_size - 1, value=min(10, chunk_size - 1), step=5)

if text:
    chunks = chunk_text(text, chunk_size, overlap)

    st.subheader(f"Result: {len(chunks)} chunk(s)")
    colors = ["#FFE5E5", "#E5F0FF", "#E5FFE9", "#FFF6E5", "#F3E5FF"]
    for i, chunk in enumerate(chunks):
        st.markdown(
            f"<div style='background-color:{colors[i % len(colors)]}; "
            f"padding:10px; border-radius:6px; margin-bottom:8px;'>"
            f"<b>Chunk {i}</b> ({len(chunk.split())} words)<br>{chunk}</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    st.subheader("🔍 Test retrieval: whole description vs. individual chunks")
    query = st.text_input("Try a specific query about part of this text:", placeholder="e.g. a thief helping someone")

    if query:
        query_vec = model.encode(query, normalize_embeddings=True)

        whole_vec = model.encode(text, normalize_embeddings=True)
        whole_score = float(util.cos_sim(query_vec, whole_vec))

        chunk_scores = []
        for chunk in chunks:
            chunk_vec = model.encode(chunk, normalize_embeddings=True)
            chunk_scores.append(float(util.cos_sim(query_vec, chunk_vec)))

        best_chunk_idx = int(np.argmax(chunk_scores))

        st.write("**Similarity to your query:**")
        result_df = pd.DataFrame(
            {
                "Text unit": ["Whole description (no chunking)"] + [f"Chunk {i}" for i in range(len(chunks))],
                "Similarity score": [whole_score] + chunk_scores,
            }
        )
        st.bar_chart(result_df.set_index("Text unit"))

        if max(chunk_scores) > whole_score:
            st.success(
                f"Chunk {best_chunk_idx} scored **{chunk_scores[best_chunk_idx]:.3f}** vs. "
                f"**{whole_score:.3f}** for the whole description. "
                "This is chunking helping — the specific part of the text matched your query "
                "much more precisely than the diluted whole-description average did."
            )
        else:
            st.info(
                f"Here the whole description ({whole_score:.3f}) scored about as well as the "
                f"best chunk ({max(chunk_scores):.3f}). This happens when the query matches "
                "the overall theme rather than one specific detail — chunking helps most on "
                "queries about a *sub-topic*, not the general gist."
            )