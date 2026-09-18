"""Re-embed vector-store chunks produced by a different embedding model than the configured one.

Usage: python -m scripts.reindex_embeddings
(The API also does this automatically on startup.)
"""
from app.database import SessionLocal, init_db
from app.rag.embeddings import get_embedder
from app.rag.store import reindex_stale_chunks

if __name__ == "__main__":
    init_db()
    with SessionLocal() as db:
        n = reindex_stale_chunks(db)
    print(f"Re-embedded {n} chunk(s) with {get_embedder().name}")
