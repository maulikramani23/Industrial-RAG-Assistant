
from src.document_processing.text_chunker import chunk_text


sample_text = " ".join(
    [f"word{i}" for i in range(1, 1201)]
)

chunks = chunk_text(
    text=sample_text,
    chunk_size=500,
    chunk_overlap=100
)

print("TEXT CHUNKING TEST")
print("------------------")

for index, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {index}")
    print("Word count:", len(chunk.split()))
    print("First words:", " ".join(chunk.split()[:5]))
    print("Last words:", " ".join(chunk.split()[-5:]))

# Verify number of chunks and overlap
assert len(chunks) == 3
assert len(chunks[0].split()) == 500
assert len(chunks[1].split()) == 500
assert len(chunks[2].split()) == 400

# Verify overlap between chunks
assert chunks[0].split()[-100:] == chunks[1].split()[:100]
assert chunks[1].split()[-100:] == chunks[2].split()[:100]

print("\nAll text chunking tests passed!")
