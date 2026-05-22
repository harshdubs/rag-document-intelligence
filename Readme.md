# RAG Document Intelligence

A production-grade RAG (Retrieval Augmented Generation) system that lets you chat with any PDF document using natural language. Upload a PDF, ask questions, and get context-aware answers with conversation memory.

## 🔴 Live Demo
- 🤗 HuggingFace Space: https://harshdubs-rag-document-intelligence.hf.space
- 📡 API Backend: https://rag-document-intelligence-production-9c6c.up.railway.app

## 🏗️ Architecture
PDF → PyPDFLoader → RecursiveCharacterTextSplitter (500 chunk, 50 overlap) → HuggingFaceEmbeddings (all-MiniLM-L6-v2) → Pinecone VectorDB → Groq llama-3.1-8b-instant → Answer

## 🛠️ Tech Stack
| Technology | Purpose |
|---|---|
| FastAPI | REST API backend with /upload and /ask endpoints |
| LangChain | RAG pipeline orchestration and LCEL chain |
| Pinecone | Cloud vector database for storing embeddings |
| HuggingFace | sentence-transformers for text embeddings |
| Groq | LLM inference with llama-3.1-8b-instant |
| Gradio | Frontend demo UI hosted on HuggingFace Spaces |
| Docker | Containerized backend deployment |

## 📡 API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Health check |
| POST | /upload | Upload PDF, builds vectorstore and QA chain |
| POST | /ask | Takes question, returns answer with conversation memory |

## ⚙️ Local Setup

```bash
# Clone the repo
git clone https://github.com/harshdubs/rag-document-intelligence
cd rag-document-intelligence

# Create and activate virtual environment
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r backend/requirements.txt
pip install gradio

# Set environment variables
cp .env.example .env
# Add your GROQ_API_KEY and PINECONE_API_KEY to .env

# Run backend
cd backend
uvicorn api:app --reload

# Run frontend (separate terminal)
python frontend/app.py
```

## 🔑 Environment Variables
```
GROQ_API_KEY=your_groq_api_key
PINECONE_API_KEY=your_pinecone_api_key
```