
from src.document_processing.pdf_loader import load_pdf
from src.document_processing.text_cleaner import clean_text
from src.document_processing.text_chunker import chunk_text


def process_pdf(
    file_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> list[dict]:
    """
    Process a PDF document by extracting, cleaning,
    and splitting its text into chunks.

    Each chunk retains its original document name
    and PDF page number.

    Args:
        file_path: Path to the PDF document.
        chunk_size: Maximum number of words per chunk.
        chunk_overlap: Number of overlapping words.

    Returns:
        A list of processed text chunks with metadata.
    """

    # Step 1: Extract text from the PDF
    pages = load_pdf(file_path)

    processed_chunks = []

    # Step 2: Process each page independently
    for page in pages:

        # Clean extracted text
        cleaned_text = clean_text(page["text"])

        # Split cleaned text into chunks
        page_chunks = chunk_text(
            text=cleaned_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        # Step 3: Store chunks with metadata
        for chunk_index, chunk in enumerate(page_chunks, start=1):

            processed_chunks.append({
                "text": chunk,
                "metadata": {
                    "source": page["metadata"]["source"],
                    "page": page["metadata"]["page"],
                    "chunk_index": chunk_index
                }
            })

    return processed_chunks
