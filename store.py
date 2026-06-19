"""
The simplest possible vector store: a JSON file holding chunks + their embeddings,
and brute-force cosine similarity search over them with numpy.

No FAISS, no Azure AI Search, no Pinecone. At a few thousand chunks this is
plenty fast, and you can SEE every step instead of trusting a library.
"""
import json
import os
import numpy as np

STORE_PATH = os.path.join(os.path.dirname(__file__), "store.json")


def save_store(chunks: list[dict]) -> None:
    """
    chunks: list of {"text": str, "embedding": list[float], "source": str, "chunk_id": int}
    """
    with open(STORE_PATH, "w") as f:
        json.dump(chunks, f)
    print(f"Saved {len(chunks)} chunks to {STORE_PATH}")


def load_store() -> list[dict]:
    if not os.path.exists(STORE_PATH):
        raise FileNotFoundError(
            f"No store found at {STORE_PATH}. Run `python ingest.py` first."
        )
    with open(STORE_PATH, "r") as f:
        return json.load(f)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def search(query_embedding: list[float], k: int = 3) -> list[dict]:
    """
    Returns the top-k chunks most similar to the query, each with a
    'score' field added so you can see how confident the match was.
    """
    chunks = load_store()
    scored = []
    for chunk in chunks:
        score = cosine_similarity(query_embedding, chunk["embedding"])
        scored.append({**chunk, "score": score})

    scored.sort(key=lambda c: c["score"], reverse=True)
    return scored[:k]