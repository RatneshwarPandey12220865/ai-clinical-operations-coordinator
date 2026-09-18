"""Vector store + ingestion pipeline.

`LocalVectorStore` keeps embeddings in the relational DB, which is fine for
thousands of chunks. For production scale, implement the same two methods
against pgvector, Qdrant or Pinecone.
"""
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Document, DocumentChunk, DocumentStatus, Patient
from app.phi import PHIMasker
from app.rag.embeddings import cosine, get_embedder
from app.rag.parser import chunk_text


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    chunk_index: int
    text: str
    score: float

    @property
    def ref(self) -> str:
        return f"doc:{self.document_id}#{self.chunk_index}"


class LocalVectorStore:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.embedder = get_embedder()

    def add(self, document: Document, chunks: list[str]) -> None:
        for i, (text, vector) in enumerate(zip(chunks, self.embedder.embed(chunks))):
            self.db.add(DocumentChunk(
                document_id=document.id, patient_id=document.patient_id,
                department_id=document.department_id, chunk_index=i,
                text=text, embedding=vector, embedding_model=self.embedder.name,
            ))

    def search(self, query: str, department_id: int, patient_id: int | None = None,
               top_k: int = 4) -> list[RetrievedChunk]:
        # Access scope is applied as a hard pre-filter, never left to the LLM.
        q = self.db.query(DocumentChunk).filter(DocumentChunk.department_id == department_id,
                                                DocumentChunk.embedding_model == self.embedder.name)
        if patient_id is not None:
            q = q.filter(DocumentChunk.patient_id == patient_id)
        qvec = self.embedder.embed([query])[0]
        scored = [
            RetrievedChunk(c.id, c.document_id, c.chunk_index, c.text, cosine(qvec, c.embedding))
            for c in q.all()
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


def reindex_stale_chunks(db: Session, batch_size: int = 64) -> int:
    """Re-embed chunks produced by a different model than the active embedder. Returns rows updated."""
    embedder = get_embedder()
    updated = 0
    while True:
        batch = (db.query(DocumentChunk).filter(DocumentChunk.embedding_model != embedder.name)
                 .order_by(DocumentChunk.id).limit(batch_size).all())
        if not batch:
            return updated
        for chunk, vector in zip(batch, embedder.embed([c.text for c in batch])):
            chunk.embedding, chunk.embedding_model = vector, embedder.name
        db.commit()
        updated += len(batch)


def ingest_document(db: Session, document: Document, raw_text: str) -> Document:
    """Mask PHI -> chunk -> embed -> index. Only masked text reaches the vector store."""
    settings = get_settings()
    try:
        patient = db.get(Patient, document.patient_id) if document.patient_id else None
        ns = f"D{document.id}"
        masker = PHIMasker.for_patient(patient, ns) if patient else PHIMasker(namespace=ns)
        masked = masker.mask(raw_text)
        document.phi_map = masker.mapping
        document.raw_text = raw_text  # encrypted at rest
        document.masked_text = masked
        document.phi_entities_found = masker.entities_found
        chunks = chunk_text(masked, settings.chunk_size, settings.chunk_overlap)
        LocalVectorStore(db).add(document, chunks)
        document.status = DocumentStatus.INDEXED
    except Exception as exc:  # noqa: BLE001 - record failure on the document
        db.rollback()
        document = db.merge(document)
        document.status = DocumentStatus.FAILED
        document.error = str(exc)
    db.commit()
    return document
