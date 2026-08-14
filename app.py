"""
Book recommendation app - retrieval-augmented generation demo.
Retrieves matching book chunks from FAISS, then asks Gemini to write a
recommendation based on what got retrieved.

Run: streamlit run app.py
"""

import pickle

import faiss
import numpy as np
import streamlit as st
from google import genai
from sentence_transformers import SentenceTransformer

TOP_K = 3

st.set_page_config(page_title="The Reading Room", page_icon="📖", layout="centered")

# --- Design system: fonts + a library index-card aesthetic ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500&family=IBM+Plex+Mono:wght@500&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    .hero-title {
        font-family: 'Playfair Display', serif;
        font-size: 2.6rem;
        font-weight: 700;
        color: #F3EFE7;
        margin-bottom: 0.1rem;
        letter-spacing: 0.5px;
    }
    .hero-underline {
        width: 64px;
        height: 3px;
        background: #C9A227;
        margin: 0.4rem 0 0.9rem 0;
        border-radius: 2px;
    }
    .hero-tagline {
        font-style: italic;
        color: #A8ADC4;
        font-size: 1.02rem;
        margin-bottom: 1.6rem;
    }

    .section-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #6F8F7A;
        margin: 1.6rem 0 0.6rem 0;
        border-bottom: 1px solid #333B5C;
        padding-bottom: 6px;
    }

    /* Library index card for each retrieved chunk */
    .index-card {
        border: 1px dashed #4A5178;
        background: #1B2340;
        border-radius: 4px;
        padding: 14px 16px;
        margin-bottom: 12px;
        position: relative;
    }
    .index-card-title {
        font-family: 'Playfair Display', serif;
        font-size: 1.05rem;
        color: #F3EFE7;
        margin-bottom: 2px;
        padding-right: 90px;
    }
    .index-card-meta {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        color: #6F8F7A;
        margin-bottom: 8px;
    }
    .index-card-score {
        position: absolute;
        top: 14px;
        right: 14px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        color: #12172A;
        background: #C9A227;
        padding: 2px 8px;
        border-radius: 3px;
        font-weight: 500;
    }
    .index-card-text {
        color: #D8D3C8;
        font-size: 0.92rem;
        line-height: 1.5;
    }

    /* Librarian's note - the final recommendation */
    .librarian-note {
        border-left: 3px solid #C9A227;
        background: #1B2340;
        padding: 16px 20px;
        border-radius: 0 6px 6px 0;
        margin-top: 8px;
    }
    .librarian-note-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: #C9A227;
        margin-bottom: 8px;
    }
    .librarian-note-text {
        font-family: 'Playfair Display', serif;
        font-size: 1.08rem;
        color: #F3EFE7;
        line-height: 1.6;
        font-style: italic;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_generator():
    # key comes from .streamlit/secrets.toml, not hardcoded
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


@st.cache_resource
def load_index_and_chunks():
    index = faiss.read_index("data/faiss_index.bin")
    if hasattr(index, "nprobe"):
        index.nprobe = 10  # how many clusters to search - IndexIVFFlat only
    with open("data/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)  # list of (book_title, chunk_id, chunk_text)
    return index, chunks


def retrieve(query, embed_model, index, chunks, top_k=TOP_K):
    q_vec = embed_model.encode([query], normalize_embeddings=True)
    q_vec = np.array(q_vec, dtype="float32")
    scores, ids = index.search(q_vec, top_k)
    results = []
    for rank, i in enumerate(ids[0]):
        title, chunk_id, text = chunks[i]
        results.append((title, chunk_id, text, float(scores[0][rank])))
    return results


def generate_recommendation(query, retrieved_chunks, client):
    context = "\n\n".join(
        f"Book: {title}\nDescription: {desc}" for title, chunk_id, desc, _ in retrieved_chunks
    )
    prompt = (
        "A reader is looking for a book. Using ONLY the books listed below, "
        "recommend the single best match. Respond in 2-3 full sentences: "
        "name the book and explain specifically why it fits the reader's request. "
        "Do not respond with just a title.\n\n"
        f"{context}\n\nReader's request: {query}\n\nYour recommendation:"
    )
    response = client.models.generate_content(model="gemini-3.1-flash-lite", contents=prompt)
    return response.text


# --- Hero ---
st.markdown('<div class="hero-title">The Reading Room</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-underline"></div>', unsafe_allow_html=True)

with st.spinner("Opening the library..."):
    embed_model = load_embedding_model()
    generator = load_generator()
    index, chunks = load_index_and_chunks()

query = st.text_input(
    "What are you looking for?",
    placeholder="e.g. something like Harry Potter but darker",
    label_visibility="collapsed",
)

show_retrieval = st.checkbox("Show the librarian's search (the 'R' in RAG)", value=True)

if query:
    with st.spinner("Searching the shelves..."):
        retrieved = retrieve(query, embed_model, index, chunks)

    if show_retrieval:
        st.markdown('<div class="section-label">Matched Passages</div>', unsafe_allow_html=True)
        for rank, (title, chunk_id, text, score) in enumerate(retrieved, start=1):
            st.markdown(
                f"""
                <div class="index-card">
                    <div class="index-card-score">sim {score:.3f}</div>
                    <div class="index-card-title">{rank}. {title}</div>
                    <div class="index-card-meta">chunk {chunk_id}</div>
                    <div class="index-card-text">{text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.spinner("The librarian is writing her note..."):
        answer = generate_recommendation(query, retrieved, generator)

    st.markdown('<div class="section-label">Recommendation</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="librarian-note">
            <div class="librarian-note-text">{answer}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )