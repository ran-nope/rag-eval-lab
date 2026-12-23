from pypdf import PdfReader
import re

CHUNK_SIZE = 600
OVERLAP = 100


def chunk_page(text, page_number, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    text = " ".join(text.split())
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        piece = text[start:start + chunk_size]
        if len(piece) < 50:
            continue
        chunks.append({"page": page_number, "text": piece})
    return chunks


def load_chunks(path, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    reader = PdfReader(path)
    all_chunks = []
    for i, page in enumerate(reader.pages, start=1):
        all_chunks.extend(chunk_page(page.extract_text()
                          or "", i, chunk_size, overlap))
    return all_chunks


def chunk_page_sentences(text, page_number, max_chars=300):
    text = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) + 1 > max_chars and current:
            chunks.append({"page": page_number, "text": current.strip()})
            current = sentence
        else:
            current = current + " " + sentence
    if len(current.strip()) >= 50:
        chunks.append({"page": page_number, "text": current.strip()})
    return chunks


def load_chunks_sentences(path, max_chars=300):
    reader = PdfReader(path)
    all_chunks = []
    for i, page in enumerate(reader.pages, start=1):
        all_chunks.extend(chunk_page_sentences(
            page.extract_text() or "", i, max_chars))
    return all_chunks


if __name__ == "__main__":
    chunks = load_chunks("data/attention.pdf")
    print("total chunks:", len(chunks))
