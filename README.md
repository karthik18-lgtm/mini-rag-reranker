# Mini RAG + Reranker Project

## Overview

This project implements a Retrieval-Augmented Generation (RAG) system enhanced with a hybrid reranker for answering questions based on industrial safety PDF documents.

- PDFs are chunked, embedded using sentence-transformers and stored in SQLite.
- A FAISS vector index enables fast semantic search on chunks.
- A BM25-based hybrid reranker improves relevance ranking.
- FastAPI serves an `/ask` endpoint to query the system.
- Results are returned with answer chunks and citations.

---

## Setup

1. Clone or download the project repository.

2. Create and activate a Python virtual environment:

python3 -m venv venv
source venv/bin/activate

text

3. Install required packages:

pip install -r requirements.txt

text

Or install dependencies directly:

pip install fastapi uvicorn sentence-transformers faiss-cpu pymupdf rank_bm25 scikit-learn numpy requests

text

4. Place your industrial safety PDF documents in `data/industrial-safety-pdfs/`.

5. Ensure `sources.json` and `questions.json` are in the `data/` folder.

---

## Running the Pipeline

### 1. Ingest and Chunk

python ingest.py

text

This extracts text chunks from PDFs and stores them in SQLite.

### 2. Build Embeddings & Index

python index.py

text

This creates embeddings and builds the FAISS index.

### 3. Run API Server

python3 -m uvicorn api:app --reload

text

The API will be available at `http://127.0.0.1:8000`.

---

## Querying with the API

Send POST requests to `/ask` endpoint with JSON payload containing:

{
"q": "What are common machine hazards?",
"k": 3,
"mode": "hybrid"
}

text

Example curl command:

curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"q":"What are common machine hazards?","k":3,"mode":"hybrid"}'

text

---

## Testing All Questions and Saving Results

Use the provided `auto_test_api.py` script to automatically query all `questions.json` and save answers in CSV:

python3 auto_test_api.py

text

The output file is `api_test_results.csv`.

---

## Notes

- Answers are truncated for concise responses.
- You can extend summary or add other LLM integrations.
- The hybrid reranker uses semantic embeddings plus BM25 scoring.
- The system is designed for ease of experimentation and extension.


