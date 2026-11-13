# Foundry Local Multi-Agent System

A prototype demonstrating a **hierarchical multi-agent architecture** using Microsoft Foundry Local for fully local, private AI operations.

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        USER QUERY                                    │
└─────────────────────────────────┬───────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    PARENT ORCHESTRATOR AGENT                         │
│                    (Intent Identification & Routing)                 │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  • Analyzes user intent                                      │   │
│  │  • Routes to appropriate child agent                         │   │
│  │  • Aggregates and formats final response                     │   │
│  │  • Model: qwen2.5-7b (tool-calling capable)                  │   │
│  └─────────────────────────────────────────────────────────────┘   │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
          ┌─────────────────┼─────────────────┐
          │                 │                 │
          ▼                 ▼                 ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│   RAG AGENT     │ │  NETWORK AGENT  │ │  GENERAL AGENT  │
│ (Local Search)  │ │ (API Calls)     │ │ (Conversation)  │
├─────────────────┤ ├─────────────────┤ ├─────────────────┤
│ • Vector store  │ │ • HTTP/REST     │ │ • Chat/QA       │
│ • Doc ingestion │ │ • Internal APIs │ │ • Summarization │
│ • Semantic      │ │ • Data fetching │ │ • Analysis      │
│   search        │ │ • Private       │ │                 │
│                 │ │   network ops   │ │                 │
└─────────────────┘ └─────────────────┘ └─────────────────┘
```

## 🚀 Features

### Parent Orchestrator Agent
- **Intent Classification**: Uses tool-calling to identify user intent
- **Smart Routing**: Routes queries to the most appropriate child agent
- **Response Aggregation**: Combines results from multiple agents if needed
- **Conversation Management**: Maintains context across interactions

### Child Agents

#### 1. RAG Agent (Local Knowledge Base)
- Document ingestion (PDF, TXT, MD, JSON)
- Vector embeddings using local models
- Semantic search with FAISS
- Contextual answer generation

#### 2. Network Agent (Private API Calls)
- HTTP/REST client for internal APIs
- Private network access
- Data transformation and formatting
- Secure credential handling

#### 3. General Agent (Conversation)
- General Q&A and chat
- Text summarization
- Analysis and reasoning

## 📦 Installation

```bash
# Install Foundry Local (if not already installed)
# See: https://learn.microsoft.com/en-us/azure/ai-foundry/foundry-local/get-started

# Install Python dependencies
pip install -r requirements.txt

# Download required models
foundry model download qwen2.5-7b
foundry model download phi-3-mini-4k
```

## 🎯 Quick Start

```python
from orchestrator import MultiAgentOrchestrator

# Initialize the orchestrator
orchestrator = MultiAgentOrchestrator()

# Simple query
response = orchestrator.run("What documents do we have about project Alpha?")
print(response)

# Network query
response = orchestrator.run("Fetch the latest data from our internal API")
print(response)
```

## 📁 Project Structure

```
foundry-agents/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── config.py                    # Configuration settings
├── foundry_manager.py           # Foundry Local wrapper
├── orchestrator.py              # Parent orchestrator agent
├── agents/
│   ├── __init__.py
│   ├── base_agent.py            # Base agent class
│   ├── rag_agent.py             # RAG-capable agent
│   ├── network_agent.py         # Network/API agent
│   └── general_agent.py         # General conversation agent
├── tools/
│   ├── __init__.py
│   ├── rag_tools.py             # RAG tool definitions
│   └── network_tools.py         # Network tool definitions
├── knowledge_base/
│   └── documents/               # Place documents here for RAG
├── main.py                      # Entry point
└── demo.py                      # Demo script
```

## 🔧 Configuration

Edit `config.py` to customize:
- Model aliases and settings
- API endpoints for network agent
- RAG settings (chunk size, overlap, etc.)
- Logging and debug options

## 🛡️ Privacy & Security

- **100% Local Execution**: All AI processing happens on your machine
- **No Data Leaves Your Network**: Perfect for sensitive/proprietary data
- **Private Network Access**: Network agent can access internal APIs
- **Offline Capable**: Works without internet (after model download)

## 📚 Supported Models

Models that support tool-calling (required for orchestrator):
- `qwen2.5-7b` (recommended)
- `qwen2.5-1.5b` (lighter)
- `phi-3-mini-4k`

## License

MIT License - See LICENSE file
