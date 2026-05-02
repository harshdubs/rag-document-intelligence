# RAG Document Intelligence System

A production-grade Retrieval Augmented Generation (RAG) system that lets you chat with any PDF document using natural language.

## Architecture
- **LangChain** — document loading, chunking, RAG pipeline
- **ChromaDB** — vector database for storing embeddings
- **HuggingFace** — sentence-transformers for text embeddings
- **Groq LLM** — llama-3.1-8b-instant for answer generation
- **FastAPI** — production REST API backend
- **React + Vite** — modern frontend UI
- **Docker + docker-compose** — containerized deployment

## RAG Pipeline
1. **Ingestion** — PDF loaded → split into chunks → embedded → stored in ChromaDB
2. **Retrieval** — question embedded → similar chunks found in ChromaDB
3. **Generation** — chunks + question sent to LLM → answer returned

## Project Structure
rag-document-intelligence/
├── backend/
│   ├── rag_pipeline.py      # core RAG logic
│   ├── api.py               # FastAPI endpoints
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   └── Dockerfile
├── docker-compose.yml
└── README.md

## Setup
```bash
# Backend
pip install -r backend/requirements.txt
uvicorn backend.api:app --reload

# Frontend
cd frontend
npm install
npm run dev
```

## Environment Variables