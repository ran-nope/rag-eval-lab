import json
from pathlib import Path

from chunk import chunk_page, chunk_page_sentences

LONG_TEXT = " ".join(
    f"Sentence number {i} about attention." for i in range(50))


def test_character_chunks_keep_page_and_respect_size():
    chunks = chunk_page(LONG_TEXT, page_number=7, chunk_size=300, overlap=50)
    assert chunks
    assert all(c["page"] == 7 for c in chunks)
    assert all(len(c["text"]) <= 300 for c in chunks)


def test_character_chunks_overlap():
    chunks = chunk_page(LONG_TEXT, page_number=1, chunk_size=300, overlap=50)
    # the start of chunk 2 should appear inside chunk 1 (the overlap region)
    assert chunks[1]["text"][:40] in chunks[0]["text"]


def test_sentence_chunks_do_not_split_sentences():
    chunks = chunk_page_sentences(LONG_TEXT, page_number=3, max_chars=300)
    assert chunks
    assert all(c["page"] == 3 for c in chunks)
    for c in chunks:
        assert c["text"].endswith(".")


def test_sentence_chunking_keeps_table_as_one_chunk():
    # documents the known limitation: no sentence breaks -> one oversized chunk
    table = " ".join(str(i) for i in range(200))
    chunks = chunk_page_sentences(table, page_number=9, max_chars=300)
    assert len(chunks) == 1
    assert len(chunks[0]["text"]) > 300


def test_questions_file_is_valid():
    questions = json.loads(Path("questions.json").read_text(encoding="utf-8"))
    assert len(questions) == 30
    for q in questions:
        assert q["question"].strip()
        assert q["pages"]
        assert all(1 <= p <= 15 for p in q["pages"])
