"""Document parsing and chunking."""
import io
import re


class UnsupportedDocument(ValueError):
    pass


def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        if not text.strip():
            raise UnsupportedDocument("PDF contains no extractable text (scanned PDFs need OCR)")
        return text
    if name.endswith((".txt", ".md", ".csv", ".json", ".hl7")):
        return data.decode("utf-8", errors="replace")
    raise UnsupportedDocument(f"Unsupported file type: {filename}")


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    """Paragraph-aware chunking with a character budget and overlap."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        while len(para) > size:  # split very long paragraphs on sentence/space boundaries
            cut = max(para.rfind(". ", 0, size), para.rfind(" ", 0, size))
            cut = cut + 1 if cut > size // 2 else size
            pieces, para = para[:cut].strip(), para[cut:].strip()
            if current:
                chunks.append(current)
                current = ""
            chunks.append(pieces)
        if len(current) + len(para) + 2 <= size:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                chunks.append(current)
            current = para
    if current:
        chunks.append(current)

    if overlap <= 0 or len(chunks) < 2:
        return chunks
    # Prepend the tail of the previous chunk to preserve context across boundaries.
    return [chunks[0]] + [f"{chunks[i - 1][-overlap:].lstrip()} ... {chunks[i]}" for i in range(1, len(chunks))]
