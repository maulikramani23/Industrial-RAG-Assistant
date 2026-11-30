
from pathlib import Path

from src.document_processing.document_processor import process_pdf

from src.embeddings.embedding_model import (
    load_embedding_model,
    generate_embeddings
)

from src.retrieval.vector_store import (
    create_vector_store,
    add_chunks
)


def ingest_pdf_directory(
    directory: str = "data/raw",
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> dict:
    """
    Process all PDF files in a directory and store
    their chunks and embeddings in ChromaDB.
    """

    pdf_directory = Path(directory)

    if not pdf_directory.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    pdf_files = sorted(pdf_directory.glob("*.pdf"))

    if not pdf_files:
        raise ValueError(
            f"No PDF files found in: {directory}"
        )

    all_chunks = []

    # Step 1: Process every PDF
    for pdf_path in pdf_files:

        print(f"\nProcessing: {pdf_path.name}")

        pdf_chunks = process_pdf(
            file_path=str(pdf_path),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        all_chunks.extend(pdf_chunks)

        print(f"Chunks extracted: {len(pdf_chunks)}")

    # Step 2: Connect to ChromaDB
    collection = create_vector_store()

    if not all_chunks:
        return {
            "files_processed": len(pdf_files),
            "chunks_processed": 0,
            "collection_count": collection.count()
        }

    # Step 3: Load embedding model once
    print("\nLoading embedding model...")

    model = load_embedding_model()

    # Step 4: Generate embeddings
    print("\nGenerating embeddings...")

    embeddings = generate_embeddings(
        texts=[chunk["text"] for chunk in all_chunks],
        model=model
    )

    # Step 5: Store chunks in ChromaDB
    print("\nStoring chunks in ChromaDB...")

    add_chunks(
        collection=collection,
        chunks=all_chunks,
        embeddings=embeddings
    )

    return {
        "files_processed": len(pdf_files),
        "chunks_processed": len(all_chunks),
        "collection_count": collection.count()
    }
if __name__ == "__main__":
    result = ingest_pdf_directory()

    print("\nIngestion completed successfully!")
    print(f"Files processed: {result['files_processed']}")
    print(f"Chunks processed: {result['chunks_processed']}")
    print(f"Total chunks in ChromaDB: {result['collection_count']}")