# Multi-Agent System UI
# Quick Start Guide

## Prerequisites
- Python 3.11+
- Node.js 18+
- Foundry Local running on port 51280

## Quick Start

### 1. Start Foundry Local (if not running)
```bash
foundry service start
```

### 2. Start Backend (Terminal 1)
```powershell
cd ui
.\start_backend.ps1
```
Backend will be available at: http://localhost:8000

### 3. Start Frontend (Terminal 2)
```powershell
cd ui
.\start_frontend.ps1
```
Frontend will be available at: http://localhost:5173

## Features

### 💬 Chat Interface
- Ask questions about your documents
- Real-time responses from Foundry Local LLM
- Shows source documents for each answer
- Processing time display

### 📁 Document Management
- Drag & drop file upload
- Supports: PDF, TXT, MD, DOCX, JSON
- Delete individual documents
- Clear all documents at once
- Auto-reindex after changes

### 📊 Activity Log
- Real-time activity feed via WebSocket
- Shows what's happening under the covers:
  - Document indexing
  - Query processing
  - RAG retrieval
  - LLM calls
- Color-coded log levels

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         React Frontend                               │
│                    (http://localhost:5173)                          │
├─────────────────────────────────────────────────────────────────────┤
│  Chat UI  │  Document Upload  │  Activity Logs (WebSocket)          │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       FastAPI Backend                                │
│                    (http://localhost:8000)                          │
├─────────────────────────────────────────────────────────────────────┤
│  /api/chat        │  /api/documents  │  /ws/logs                   │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    LangChain RAG v2                                  │
│  • FAISS Vector Store                                               │
│  • HuggingFace Embeddings                                           │
│  • RecursiveCharacterTextSplitter                                   │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      Foundry Local                                   │
│                 (http://localhost:51280)                            │
│                    qwen2.5-0.5b-instruct                            │
└─────────────────────────────────────────────────────────────────────┘
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/chat` | POST | Send a message to the RAG system |
| `/api/documents` | GET | List all documents |
| `/api/documents/upload` | POST | Upload a document |
| `/api/documents/{name}` | DELETE | Delete a document |
| `/api/documents` | DELETE | Delete all documents |
| `/ws/logs` | WebSocket | Real-time activity logs |
| `/api/health` | GET | Health check |
| `/api/system/info` | GET | System information |
