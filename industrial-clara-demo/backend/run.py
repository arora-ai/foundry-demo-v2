"""
Industrial CLARA v1.0 – Quick Start
Run this to start the CLARA backend server.
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from api.server import app
import uvicorn
from config import API_CONFIG

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║           🏭 Industrial CLARA v1.0                       ║
║     Edge-First AI Workforce Companion                    ║
║     Powered by Foundry Local + LangGraph                 ║
╠══════════════════════════════════════════════════════════╣
║  Agents:                                                 ║
║    📄 SOP Knowledge Agent  (RAG + FAISS)                 ║
║    📋 Shift Handover Agent (AI Summarisation)            ║
║    💬 General Agent        (Conversational)              ║
║  Router: LangGraph intent classification                 ║
╚══════════════════════════════════════════════════════════╝
""")
    uvicorn.run(
        "api.server:app",
        host=API_CONFIG["host"],
        port=API_CONFIG["port"],
        reload=True,
        reload_excludes=["venv/*", "knowledge_base/*", "knowledge_graph/ot_graph_db/*"],
    )
