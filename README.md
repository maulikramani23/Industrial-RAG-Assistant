# IndustrialDocAI
### AI-Powered Industrial Technical Documentation Assistant

IndustrialDocAI is a Retrieval-Augmented Generation (RAG) application designed to help users search and retrieve information from industrial technical documentation.

Industrial manuals often contain hundreds or thousands of pages, making it time-consuming to find specific technical information. IndustrialDocAI allows users to ask questions in natural language and receive answers based on relevant document content, together with source references.

The project demonstrates an end-to-end RAG pipeline combining semantic search, keyword-based retrieval, hybrid search, reranking, and local Large Language Model (LLM) integration.

## System Architecture

The application follows an end-to-end Retrieval-Augmented Generation (RAG) architecture.

```text
              INDUSTRIAL PDF DOCUMENTS
                        |
                        v
               PDF TEXT EXTRACTION
                        |
                        v
                 TEXT CLEANING
                        |
                        v
                  TEXT CHUNKING
                        |
                        v
              TEXT EMBEDDING MODEL
                        |
                        v
                  CHROMA DB
                        |
                        |
USER QUESTION ---------+
       |
       v
 HYBRID RETRIEVAL
       |
       +----------------------+
       |                      |
       v                      v
  VECTOR SEARCH          BM25 SEARCH
       |                      |
       +----------+-----------+
                  |
                  v
       RECIPROCAL RANK FUSION
                  |
                  v
          CROSS-ENCODER
             RERANKING
                  |
                  v
          TOP RELEVANT CHUNKS
                  |
                  v
          LOCAL LLM (QWEN2.5)
                  |
                  v
        ANSWER WITH SOURCES
                  |
                  v
          FASTAPI BACKEND
                  |
                  v
         STREAMLIT CHATBOT
```

### Main workflow

1. **Document ingestion:** Extracts text and page information from PDF documents.
2. **Text processing:** Cleans the extracted text and splits it into overlapping chunks.
3. **Embedding generation:** Converts text chunks into numerical vector representations.
4. **Vector storage:** Stores embeddings and metadata in ChromaDB.
5. **Hybrid retrieval:** Combines semantic vector search with BM25 keyword search.
6. **Result fusion:** Uses Reciprocal Rank Fusion (RRF) to combine retrieval rankings.
7. **Reranking:** Uses a Cross-Encoder to improve the relevance of retrieved passages.
8. **Answer generation:** Uses a local Qwen2.5 model through Ollama to generate answers from retrieved context.
9. **User interface:** FastAPI handles requests, while Streamlit provides the chatbot interface.

## Key Features

- **PDF Document Processing:** Extracts text and page metadata from industrial PDF manuals.
- **Text Chunking:** Splits documents into smaller, overlapping text segments for retrieval.
- **Semantic Search:** Uses Sentence Transformers to generate embeddings and ChromaDB for vector search.
- **Keyword Search:** Implements BM25 retrieval to find relevant content based on keywords.
- **Hybrid Search:** Combines vector and keyword retrieval using Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking:** Reorders retrieved passages based on their relevance to the user query.
- **Local LLM Integration:** Uses Qwen2.5 through Ollama for context-based answer generation.
- **Source References:** Provides document and PDF page references for retrieved information.
- **REST API:** Uses FastAPI to expose the RAG pipeline through an API endpoint.
- **Interactive Chatbot:** Provides a Streamlit interface for asking questions about technical documentation.

## Technology Stack

| Category | Technology | Purpose |
|---|---|---|
| Programming Language | Python 3.12 | Core application development |
| PDF Processing | PyMuPDF | Extracting text from PDF documents |
| Text Embeddings | Sentence Transformers | Converting text into vector representations |
| Embedding Model | all-MiniLM-L6-v2 | Generating semantic embeddings |
| Vector Database | ChromaDB | Storing and searching document embeddings |
| Keyword Retrieval | BM25 (rank-bm25) | Finding relevant passages using keyword matching |
| Hybrid Retrieval | Reciprocal Rank Fusion (RRF) | Combining vector and keyword search results |
| Reranking | Cross-Encoder | Improving retrieval relevance |
| Large Language Model | Qwen2.5 3B | Generating answers from retrieved context |
| Local LLM Runtime | Ollama | Running the LLM locally |
| Backend | FastAPI | Providing REST API endpoints |
| Frontend | Streamlit | Interactive chatbot interface |
| API Server | Uvicorn | Running the FastAPI application |
| Version Control | Git and GitHub | Source code management and collaboration |

## Project Structure

```text
Industrial-RAG-Assistant/
│
├── app/
│   └── streamlit_app.py          # Streamlit chatbot interface
│
├── src/
│   ├── api/
│   │   └── main.py               # FastAPI application
│   │
│   ├── document_processing/
│   │   ├── pdf_loader.py         # PDF text extraction
│   │   ├── text_cleaner.py       # Text cleaning
│   │   ├── text_chunker.py       # Document chunking
│   │   └── document_processor.py # Document processing pipeline
│   │
│   ├── embeddings/
│   │   └── embedding_model.py    # Embedding generation
│   │
│   ├── vector_store/
│   │   └── vector_store.py       # ChromaDB operations
│   │
│   └── retrieval/
│       ├── retriever.py          # Vector retrieval
│       ├── bm25_search.py        # BM25 keyword search
│       ├── hybrid_search.py     # Hybrid retrieval and RRF
│       └── reranker.py           # Cross-Encoder reranking
│
├── data/
│   ├── raw/                      # Input PDF documents
│   └── processed/                # Processed document data
│
├── tests/                        # Project tests
├── .gitignore
├── requirements.txt
└── README.md
```

*Note: This is a representative structure. Keep only the files and folders that actually exist in your repository.*

## Installation and Setup

## Retrieval Evaluation

The retrieval pipeline was evaluated using Precision@K and Recall@K to measure how effectively relevant document passages are retrieved.

### Evaluation Metrics

- **Precision@K:** Measures the proportion of retrieved passages that are relevant.
- **Recall@K:** Measures the proportion of all relevant passages that are successfully retrieved.

### Experimental Results

The following results were obtained using a small five-question evaluation dataset with K = 5.

| Retrieval Method | Precision@5 | Recall@5 |
|---|---:|---:|
| Vector Search | 0.200 | 0.900 |
| BM25 Search | 0.120 | 0.400 |
| Hybrid Search | 0.240 | 1.000 |
| Hybrid + Cross-Encoder | 0.240 | 1.000 |

### Observations

- Hybrid retrieval achieved better measured precision and recall than either individual retrieval method in this experiment.
- BM25 contributed keyword-based retrieval, while vector search captured semantic similarity.
- Cross-Encoder reranking maintained the measured results in this particular experiment.

**Note:** These results are based on a small evaluation dataset and should be treated as preliminary experimental results, not a general performance guarantee.

### 1. Clone the repository

```bash
git clone https://github.com/maulikramani23/Industrial-RAG-Assistant.git

cd Industrial-RAG-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Ollama

Download Ollama from:

https://ollama.com/

Pull the Qwen2.5 model:

```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running before asking questions.

### 5. Add your PDF documents

Place your own industrial PDF documentation inside:

```text
data/raw/
```

Only use documents you are permitted to process and share. Do not upload copyrighted manuals to the public repository.

### 6. Ingest documents

Run the document ingestion script from the project root:

```bash
python -m src.retrieval.ingest_documents
```

This processes the PDF documents, generates embeddings, and stores them in ChromaDB.

### 7. Start the FastAPI backend

Open a terminal and run:

```bash
python -m uvicorn src.api.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 8. Start the Streamlit chatbot

Open a second terminal, activate the virtual environment, and run:

```bash
python -m streamlit run app/streamlit_app.py
```

The chatbot will open in your browser.

## Limitations

The current application is a working prototype and has some limitations:

- **PDF Extraction:** Currently uses text extraction and does not include OCR for scanned documents.
- **Retrieval Evaluation:** Evaluation is based on a small five-question dataset.
- **Evidence Validation:** Source references are checked against retrieved document IDs, but semantic support for every generated claim is not fully verified.
- **Performance:** The BM25 index is rebuilt during searches, which may affect performance with larger document collections.
- **LLM Dependency:** Answer generation requires Ollama and a locally available Qwen2.5 model.
- **Production Readiness:** The application has not been validated for production or safety-critical industrial use.

## Future Improvements

Potential improvements include:

- Add OCR support for scanned PDF documents.
- Expand the evaluation dataset and improve retrieval benchmarking.
- Improve semantic evidence verification and citation accuracy.
- Optimize BM25 indexing for larger document collections.
- Add support for additional local and cloud-based LLMs.
- Improve scalability, logging, and deployment.
- Explore multilingual industrial documentation support.

## Project Status

**Status:** Working prototype

This project was developed as a hands-on learning project to understand and implement an end-to-end Retrieval-Augmented Generation system for industrial technical documentation.

