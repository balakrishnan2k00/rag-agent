"""
Step 1: Ingestion.

Reads every PDF in docs/, splits each into overlapping chunks,
embeds each chunk via Azure OpenAI, and saves the result to store.json.

Run this once whenever you add/change PDFs in docs/:
    python ingest.py
"""
import os
import glob
from pypdf import PdfReader
import tiktoken

from azure_client import embed_text
from store import save_store

DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")
CHUNK_SIZE = 500       # tokens per chunk
CHUNK_OVERLAP = 50     # tokens of overlap between consecutive chunks, so we
                        # don't cut a sentence in half right at a chunk boundary

encoder = tiktoken.get_encoding("cl100k_base")


def extract_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Token-aware chunking: splits by token count, not characters, so chunks
    map predictably to embedding model limits."""
    tokens = encoder.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunks.append(encoder.decode(chunk_tokens))
        start += chunk_size - overlap
    return chunks


def main():
    pdf_paths = glob.glob(os.path.join(DOCS_DIR, "*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in {DOCS_DIR}. Drop some PDFs there and re-run.")
        return

    all_chunks = []
    chunk_id = 0

    for path in pdf_paths:
        filename = os.path.basename(path)
        print(f"Reading {filename}...")
        text = extract_text_from_pdf(path)

        if not text.strip():
            print(f"  WARNING: no extractable text in {filename} (scanned image PDF?). Skipping.")
            continue

        text_chunks = chunk_text(text)
        print(f"  Split into {len(text_chunks)} chunks. Embedding...")

        for t in text_chunks:
            embedding = embed_text(t)
            all_chunks.append({
                "chunk_id": chunk_id,
                "source": filename,
                "text": t,
                "embedding": embedding,
            })
            chunk_id += 1

    if not all_chunks:
        print("Nothing was ingested. Check your PDFs.")
        return

    save_store(all_chunks)
    print(f"\nDone. {len(all_chunks)} chunks from {len(pdf_paths)} file(s) ready for querying.")


if __name__ == "__main__":
    main()
