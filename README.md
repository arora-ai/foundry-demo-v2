# Foundry Demo v2 — Edge AI for Manufacturing

A collection of demos showing how a multi-agent AI assistant can run **fully offline on [Foundry Local](https://github.com/microsoft/foundry-local)**, or optionally on **Azure OpenAI**, alongside a 3D factory digital twin.

## Repository map

| Folder | What it is | Stack |
|---|---|---|
| [`foundry-agents/`](foundry-agents/README.md) | Prototype of a hierarchical multi-agent system (orchestrator → RAG / network / general agents) on Foundry Local, with a small web UI | Python, FAISS, LangChain, FastAPI |
| [`industrial_clara/`](industrial_clara) | Early "Industrial CLARA v1.0" backend: SOP, handover, factory and general agents wired through a graph | Python, LangGraph, FAISS |
| [`industrial-clara-demo/`](industrial-clara-demo/README.md) | **Main, productised demo.** CLARA backend + 3D factory frontend, knowledge graph (Neo4j export), switchable LLM provider, Docker/deploy scripts | FastAPI, LangGraph, React, Three.js |
| [`millos/`](millos/README.md) | MillOS — browser-based grain-mill digital twin with SCADA integration (upstream project by Nell Watson, see its `LICENSE`); the CLARA frontend is built on it | React 19, Three.js, TypeScript, Vite |
| `chat_demo.py`, `mycode` | Small Foundry Local chat client scripts | Python, OpenAI SDK |
| [`clara-ot-purdue-architecture.html`](clara-ot-purdue-architecture.html), [`tata-agratas-architecture.html`](tata-agratas-architecture.html) | Standalone architecture pages (open in a browser) | HTML |

## Architecture (Industrial CLARA)

```mermaid
flowchart TB
    subgraph FE["Frontend :3000 — React + Three.js"]
        TW["3D Factory Digital Twin<br/>(MillOS engine)"]
        CH["CLARA chat panel"]
    end
    subgraph BE["Backend :8000 — FastAPI + LangGraph"]
        RT{"Intent router<br/>keyword pre-filter → LLM"}
        SOP["SOP agent<br/>FAISS RAG"]
        HO["Handover agent<br/>shift logs"]
        FA["Factory agent<br/>tool calling"]
        GA["General agent"]
        KG[("Knowledge graph<br/>OT / Neo4j export")]
    end
    LLM["LLM provider (LLM_PROVIDER)<br/>foundry_local = offline Qwen 2.5<br/>azure = Azure OpenAI, e.g. gpt-4.1"]

    CH -->|/api/chat| RT
    TW -.live factory state.-> CH
    RT --> SOP & HO & FA & GA
    FA --> KG
    SOP & HO & FA & GA --> LLM
```

Foundry-agents prototype (hierarchical orchestration):

```mermaid
flowchart TB
    Q["User query"] --> O["Orchestrator<br/>intent identification + routing"]
    O --> RAG["RAG agent<br/>local vector search"]
    O --> NET["Network agent<br/>HTTP / REST calls"]
    O --> GEN["General agent<br/>chat / summarisation"]
    RAG & NET & GEN --> O
```

## Quick start

**Industrial CLARA demo** (Windows 10/11, Python 3.11+, Node 18+):

```powershell
cd industrial-clara-demo
.\setup.ps1      # Foundry Local + model + Python venv + npm install
.\start.ps1      # backend :8000 + frontend :3000
```

Switch to Azure OpenAI by setting environment variables before starting the backend:

```powershell
$env:LLM_PROVIDER = "azure"
$env:AZURE_OPENAI_ENDPOINT = "https://<your-resource>.cognitiveservices.azure.com/"
$env:AZURE_OPENAI_DEPLOYMENT = "gpt-4.1"
# Auth: Entra ID via `az login` (default), or set AZURE_OPENAI_API_KEY
```

**Foundry-agents prototype:** see [`foundry-agents/README.md`](foundry-agents/README.md) and [`foundry-agents/ui/README.md`](foundry-agents/ui/README.md).

**MillOS standalone:** `cd millos; npm install; npm run dev`.

## Backend API (industrial-clara-demo)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/api/chat` | Route a message through the agent graph |
| POST | `/api/handover/log` | Record a shift log entry |
| GET / DELETE | `/api/handover/logs` | List / clear shift logs |
| POST | `/api/handover/generate` | Generate a shift handover summary |
| GET | `/api/handover/history` | Past handovers |
| GET | `/api/session/{session_id}` | Session state |

## Further reading

- [`industrial-clara-demo/README.md`](industrial-clara-demo/README.md) — setup, features, architecture
- [`industrial-clara-demo/DEMO_WRITEUP.md`](industrial-clara-demo/DEMO_WRITEUP.md) — customer-facing demo summary
- [`industrial-clara-demo/frontend/docs/`](industrial-clara-demo/frontend/docs) — 3D scene, accessibility and design docs
- [`foundry-agents/requriement_doc.md`](foundry-agents/requriement_doc.md) — original requirements

## Notes

- Secrets are never committed: use environment variables (`.env` files are git-ignored). `scada-proxy/k8s/secret.yaml` contains empty placeholders only.
- Large generated assets (`dist/`, archived `public/v0.*` builds, FAISS indexes, backup models) are excluded via `.gitignore`; the FAISS index is rebuilt from `knowledge_base/` documents.
- Private repository — internal demo material.
