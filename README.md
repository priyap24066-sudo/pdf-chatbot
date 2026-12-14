# Chat with PDF (Local RAG App)

A chatbot that answers questions from your own PDF. Runs fully on your laptop, free, with no internet needed after setup.

## How it works

PDF upload -> split into chunks -> embeddings -> ChromaDB search -> Llama 3.2 answers

## Tech stack

- Python, FastAPI
- Ollama (llama3.2 for chat, nomic-embed-text for embeddings)
- ChromaDB (vector database)
- HTML + JavaScript (streaming chat UI)

## Setup

1. Install Ollama from ollama.com
2. Download the models:

       ollama pull llama3.2
       ollama pull nomic-embed-text

3. Install libraries:

       pip install fastapi uvicorn ollama pypdf chromadb python-multipart

4. Run the app:

       uvicorn main:app --reload

5. Open http://127.0.0.1:8000, upload a PDF and ask questions.

## Features

- Streaming answers, word by word
- PDF text extraction and chunking
- Semantic search with embeddings
- Answers only from the PDF context

## Future improvements

- Page citations
- Multiple PDFs
- Persistent storage
- Claude API option