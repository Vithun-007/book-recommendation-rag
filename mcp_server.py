import os
import pickle

import faiss
from dotenv import load_dotenv
from google import genai
from mcp.server.fastmcp import FastMCP
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

load_dotenv(dotenv_path=os.path.join(BASE_DIR, ".env"))

TOP_K = 3

mcp = FastMCP("book-recommender", host="0.0.0.0", port=8000)

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index(os.path.join(BASE_DIR, "data", "faiss_index.bin"))
if hasattr(index, "nprobe"):
    index.nprobe = 10  
with open(os.path.join(BASE_DIR, "data", "chunks.pkl"), "rb") as f:
    chunks = pickle.load(f) 

gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def _retrieve(query, top_k=TOP_K):
    q_vec = embed_model.encode([query], normalize_embeddings=True)
    scores, ids = index.search(q_vec, top_k)
    results = []
    for rank, i in enumerate(ids[0]):
        title, chunk_id, text = chunks[i]
        results.append((title, chunk_id, text, float(scores[0][rank])))
    return results


@mcp.tool()
def search_books(query: str) -> str:
    """Search the book library for descriptions matching a reader's request.
    Returns the top matching book titles and description excerpts, with
    similarity scores. Use this to see what's actually in the library
    before recommending anything."""
    try:
        results = _retrieve(query)
        lines = []
        for title, chunk_id, text, score in results:
            lines.append(f"{title} (chunk {chunk_id}, similarity {score:.3f}):\n{text}")
        return "\n\n".join(lines)
    except Exception as e:
        return f"Search failed: {str(e)}. Try rephrasing the request."


@mcp.tool()
def recommend_book(query: str) -> str:
    """Recommend a specific book for a reader based on their request.
    Searches the library, then writes a short recommendation grounded in
    the actual matching book descriptions."""
    try:
        results = _retrieve(query)
        context = "\n\n".join(f"Book: {title}\nDescription: {text}" for title, _, text, _ in results)
        prompt = (
            "A reader is looking for a book. Using ONLY the books listed below, "
            "recommend the single best match. Respond in 2-3 full sentences: "
            "name the book and explain specifically why it fits the reader's request. "
            "Do not respond with just a title.\n\n"
            f"{context}\n\nReader's request: {query}\n\nYour recommendation:"
        )
        response = gemini_client.models.generate_content(model="gemini-3.1-flash-lite", contents=prompt)
        return response.text
    except Exception as e:
        return f"Couldn't generate a recommendation right now ({str(e)}). Please try again shortly."


@mcp.tool()
def compare_books(title1: str, title2: str) -> str:
    """Compare two books by title and explain how they differ in tone, plot,
    or style. Searches the library for each title's description, then asks
    for a short comparison grounded in what was actually found. Useful when
    a reader is deciding between two specific books."""
    try:
        results1 = _retrieve(title1, top_k=1)
        results2 = _retrieve(title2, top_k=1)
        if not results1 or not results2:
            return "Couldn't find a match for one or both titles in the library."

        title_a, _, text_a, score_a = results1[0]
        title_b, _, text_b, score_b = results2[0]

        context = (
            f"Book A: {title_a}\nDescription: {text_a}\n\n"
            f"Book B: {title_b}\nDescription: {text_b}"
        )
        prompt = (
            "Compare these two books for a reader trying to choose between them. "
            "In 2-3 sentences, describe how they differ in tone, plot, or style, "
            "using only the descriptions below.\n\n"
            f"{context}\n\nComparison:"
        )
        response = gemini_client.models.generate_content(model="gemini-3.1-flash-lite", contents=prompt)

        note = ""
        if score_a < 0.3 or score_b < 0.3:
            note = "\n\n(Note: one of these matches was weak - the library may not contain the exact title requested.)"

        return response.text + note
    except Exception as e:
        return f"Couldn't compare these books right now ({str(e)}). Please try again shortly."


if __name__ == "__main__":
    import sys

    if "--http" in sys.argv:
        mcp.run(transport="streamable-http")
    else:
        mcp.run()