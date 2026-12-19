from pathlib import Path

from src.config import PATH_ROOT
from src.ingestion.chunker import chunks_all

chunks = chunks_all(PATH_ROOT)

print(f"Total chunks: {len(chunks)}")

print("\nFirst 5 chunks:")

for chunk in chunks[:5]:
    print("=" * 60)
    print("Text:", chunk["text"][:300])
    print("Metadata:", chunk["metadata"])