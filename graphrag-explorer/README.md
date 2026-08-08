# GraphRAG Explorer

GraphRAG Explorer is a full-stack playground for cross-document retrieval comparison using three modes: classic vector retrieval (Azure AI Search), graph retrieval (Graph RAG), and hybrid retrieval.

## Architecture

```text
Azure Blob Storage
        |
        v
Azure Document Intelligence
        |
        v
      Chunks
     /   |   \
    v    v    v
AI Search  OpenAI Embeddings  Cosmos DB (Gremlin Graph)
```

## Prerequisites

- Python 3.11+
- Node.js 18+
- Azure subscription

## Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env       # then fill in your values

cd ../frontend
npm install
```

## Running

```bash
# Backend
cd backend && uvicorn app.main:app --reload --port 8000

# Frontend
cd frontend && npm run dev
```
