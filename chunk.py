from pypdf import PdfReader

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


if __name__ == "__main__":
    chunks = load_chunks("data/attention.pdf")
    print("total chunks:", len(chunks))
