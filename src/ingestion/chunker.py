from pathlib import Path
from src.config import PATH_ROOT
from src.config import settings
from langchain_text_splitters import (
    Language,
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter
)
import hashlib

def build_source_url(file_path: Path) -> str:
    """Turn docs/en/docs/tutorial/security/first-steps.md into a live URL."""
    rel = file_path.relative_to(PATH_ROOT).with_suffix("")
    parts = [p for p in rel.parts if p != "index"]
    return f"{settings.base_url}/{'/'.join(parts)}/" if parts else f"{settings.base_url}/"


def get_document_id(file_path: Path) -> str:
    return hashlib.sha256(
        str(file_path.resolve()).encode("utf-8")
    ).hexdigest()[:16]


def chunk_document(text: str, file_path: Path, chunk_size: int = 1000, chunk_overlap: int = 150, min_chunk_len: int = 50):
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")],
        strip_headers=True
    )
    sections = header_splitter.split_text(text=text)

    recursive_splitter = RecursiveCharacterTextSplitter(
        Language.MARKDOWN,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    pieces = recursive_splitter.split_documents(sections)

    source_url = build_source_url(file_path)
    document_id = get_document_id(file_path)
    chunks = []

    for i, piece in enumerate(pieces):
        body = piece.page_content.strip()
        if len(body) < min_chunk_len:
            continue

        heading_path = " > ".join(
            piece.metadata[k] for k in ("h1", "h2", "h3", "h4") if k is piece.metadata
        )

        chunks.append({
            "text": f"{heading_path}\n\n{body}" if heading_path else body,
            "metadata": {
                "document_id": document_id,
                "file": str(file_path),
                "title": piece.metadata.get("h1", file_path.stem),
                "heading_path": heading_path,
                "url": source_url,
                "chunk_index": i,
            },
        })

    return chunks

def chunks_all(docs_root: Path = PATH_ROOT) -> list[dict]:
    all_chunks = []
    for path in sorted(docs_root.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_document(text, path))

    return all_chunks