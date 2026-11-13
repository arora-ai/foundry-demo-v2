# Industrial CLARA

**Edge-First AI Workforce Companion for Manufacturing**

Industrial CLARA is a locally-deployed AI assistant for manufacturing plant operators. It combines a 3D factory digital twin with a multi-agent AI backend powered by [Foundry Local](https://github.com/microsoft/foundry-local) — Microsoft's edge AI runtime — enabling natural language interaction with factory systems in airgapped environments.

```mermaid
flowchart LR
    UI["React + Three.js<br/>3D Factory Twin + CLARA Chat :3000"] -->|/api/*| API["FastAPI :8000"]
    API --> R{"Intent Router<br/>keyword pre-filter → LLM"}
    R --> SOP["SOP Agent<br/>FAISS RAG"]
    R --> HO["Handover Agent<br/>shift logs"]
    R --> FA["Factory Agent<br/>tool calling"]
    R --> GA["General Agent"]
    SOP & HO & FA & GA --> C["Compose response"]
    C --> LLM["LLM provider<br/>Foundry Local (offline) or Azure OpenAI"]
```

---

## Features

- **SOP Knowledge Agent** — RAG-powered retrieval of Standard Operating Procedures using FAISS + sentence-transformers
- **Shift Handover Agent** — AI-generated shift handover summaries with historical log tracking
- **Factory Control Agent** — LLM tool-calling for machine control, telemetry, alarms, and OEE metrics
- **General Agent** — Conversational assistant for general manufacturing queries
- **3D Factory Digital Twin** — Interactive React Three Fiber visualization with real-time SCADA data
- **LangGraph Orchestration** — Intent-based routing across all agents with keyword pre-filter + LLM fallback

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│  Frontend (React + Three.js)            :3000              │
│  ┌──────────────────┐  ┌──────────────────────────────┐    │
│  │ 3D Factory Twin  │  │ CLARA Chat Panel             │    │
│  │ (MillOS Engine)  │  │ (Natural Language Interface)  │    │
│  └──────────────────┘  └──────────┬───────────────────┘    │
│                                   │ /api/* (Vite proxy)    │
├───────────────────────────────────┼────────────────────────┤
│  Backend (FastAPI + LangGraph)    │  :8000                 │
│  ┌────────────────────────────────▼──────────────────┐     │
│  │               Intent Router                       │     │
│  │  (keyword pre-filter → LLM classification)        │     │
│  └──┬──────────┬──────────┬──────────┬───────────────┘     │
│     │          │          │          │                      │
│  ┌──▼──┐   ┌──▼──┐   ┌──▼──┐   ┌──▼──────┐               │
│  │ SOP │   │Shift│   │Fact.│   │ General │               │
│  │Agent│   │Hand.│   │Agent│   │  Agent  │               │
│  └──┬──┘   └──┬──┘   └──┬──┘   └──┬──────┘               │
│     │FAISS    │Logs     │Tools    │                        │
│     │RAG      │History  │Calling  │                        │
│  └──────────────────────────────────────────────────┘      │
├────────────────────────────────────────────────────────────┤
│  Foundry Local (Edge AI Runtime)                           │
│  Model: qwen2.5-0.5b-instruct  (runs 100% offline)        │
└────────────────────────────────────────────────────────────┘
```

## Prerequisites

- **Windows 10/11** (Foundry Local requirement)
- **Python 3.11+** (on PATH)
- **Node.js 18+** and npm (on PATH)
- **winget** (ships with Windows 11; on Windows 10, install "App Installer" from the Microsoft Store)

## Quick Start (One-Click Setup)

The setup script installs **everything** — Foundry Local, the AI model, Python packages, and Node.js packages:

```powershell
git clone <repo-url> industrial-clara-demo
cd industrial-clara-demo

# Install all dependencies (Foundry Local + model + Python + Node.js)
.\setup.ps1
```

This will:
1. Install **Foundry Local** via winget (Microsoft's edge AI runtime)
2. Download and load the **Qwen 2.5 0.5B** model (~0.8 GB, runs fully offline)
3. Create a Python virtual environment and install backend packages
4. Run `npm install` for the frontend

### Start the App

After setup, launch everything with one command:

```powershell
.\start.ps1
```

Or start each component manually:

```powershell
# Terminal 1 – Backend
cd backend
venv\Scripts\Activate.ps1
$env:FOUNDRY_ENDPOINT = "http://127.0.0.1:<port>/v1"   # port shown by: foundry service status
python run.py

# Terminal 2 – Frontend
cd frontend
npm run dev
```

Open `http://localhost:3000` in your browser.

### Setup Options

Skip specific steps if you've already installed them:

```powershell
.\setup.ps1 -SkipFoundry     # Already have Foundry Local
.\setup.ps1 -SkipModel       # Already downloaded the model
.\setup.ps1 -SkipBackend     # Already set up Python venv
.\setup.ps1 -SkipFrontend    # Already ran npm install
```

## Usage

Click the **CLARA** chat button in the bottom-right corner of the 3D factory view and try:

| Query Type | Example |
|---|---|
| SOP Lookup | *"What is the electrode mixing procedure?"* |
| Shift Handover | *"Generate a shift handover summary"* |
| Factory Control | *"Start the mixer"* / *"Show me current alarms"* |
| Metrics | *"What's the OEE for today?"* |
| General | *"What PPE is required in Zone B?"* |

## Project Structure

```
industrial-clara-demo/
├── setup.ps1                   # One-click install (Foundry + model + deps)
├── start.ps1                   # Launch backend + frontend
├── backend/                    # Python backend
│   ├── agents/                 # LangGraph agent implementations
│   │   ├── factory_agent.py    # Machine control via LLM tool-calling
│   │   ├── handover_agent.py   # Shift handover with seed data
│   │   ├── sop_agent.py        # RAG-powered SOP retrieval
│   │   └── general_agent.py    # General conversational agent
│   ├── api/
│   │   └── server.py           # FastAPI endpoints
│   ├── graphs/
│   │   └── clara_graph.py      # LangGraph orchestration pipeline
│   ├── models/
│   │   └── state.py            # Pydantic state models
│   ├── knowledge_base/
│   │   └── sops/               # Sample battery manufacturing SOPs
│   ├── config.py               # Configuration (models, RAG, shifts)
│   ├── requirements.txt
│   └── run.py                  # Entry point
└── frontend/                   # React + Three.js digital twin
    ├── src/
    │   ├── components/
    │   │   └── ClaraChat.tsx    # CLARA chat interface
    │   └── stores/
    │       ├── claraStore.ts    # Chat state management
    │       └── factoryBridge.ts # Live factory state bridge
    ├── index.html
    ├── vite.config.ts           # Dev proxy config
    └── package.json
```

## Configuration

Environment variables:

| Variable | Default | Description |
|---|---|---|
| `FOUNDRY_ENDPOINT` | `http://127.0.0.1:5273/v1` | Foundry Local API endpoint |

Model assignments can be changed in `backend/config.py` under the `MODELS` dictionary.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/api/chat` | Send a message to CLARA |
| `POST` | `/api/handover/log` | Add a shift log entry |
| `GET` | `/api/handover/logs` | Get current shift logs |
| `POST` | `/api/handover/generate` | Generate handover summary |
| `GET` | `/api/handover/history` | Get historical handovers |

## Technology Stack

- **Foundry Local** — Microsoft edge AI runtime (offline LLM inference)
- **LangGraph** — Multi-agent orchestration with conditional routing
- **LangChain** — LLM integration, tool-calling, embeddings
- **FAISS** — Vector similarity search for SOP retrieval
- **FastAPI** — Backend API server
- **React Three Fiber** — 3D factory visualization
- **Zustand** — State management
- **Vite** — Frontend build tool with API proxy

## License

- Backend (Industrial CLARA): Proprietary
- Frontend (3D Factory Twin): Based on [MillOS](https://github.com/NellWatson/MillOS) — MIT License (c) 2025 Nell Watson
