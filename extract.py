from pypdf import PdfReader

reader = PdfReader("data/attention.pdf")
print("pages:", len(reader.pages))

for i, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    print(f"page {i}: {len(text)} characters")

print("\n--- first 500 chars of page 1 ---")
print(reader.pages[0].extract_text()[:500])
