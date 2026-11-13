"""
Industrial CLARA v1.0 - Configuration
Edge-first AI for manufacturing workforce intelligence
"""
import os
from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================
BASE_DIR = Path(__file__).parent
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base" / "sops"
FAISS_INDEX_DIR = BASE_DIR / "knowledge_base" / "faiss_index"

KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)
FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# FOUNDRY LOCAL (Edge AI Runtime)
# =============================================================================
FOUNDRY_ENDPOINT = os.getenv("FOUNDRY_ENDPOINT", "http://127.0.0.1:59279/v1")

# Model assignments  (use aliases that are currently loaded in Foundry Local)
MODELS = {
    "router": "qwen2.5-0.5b-instruct-generic-cpu:4",              # Intent routing (fast, supports tool-calling)
    "sop_agent": "qwen2.5-0.5b-instruct-generic-cpu:4",           # SOP retrieval + structured answers
    "handover_agent": "qwen2.5-0.5b-instruct-generic-cpu:4",      # Shift handover summarisation
    "general_agent": "qwen2.5-0.5b-instruct-generic-cpu:4",       # General Q&A
    "factory_agent": "qwen2.5-0.5b-instruct-generic-cpu:4",       # Factory control + telemetry
}

# =============================================================================
# LLM PROVIDER SWITCH   (foundry_local = edge/offline default · azure = cloud)
# =============================================================================
# Flip the whole backend between Foundry Local and Azure with ONE env var.
# UI and agent code are unchanged. Azure auth uses an Entra ID token (az login /
# DefaultAzureCredential) unless AZURE_OPENAI_API_KEY is set — no secret in code.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "foundry_local").strip().lower()

# Azure AI Foundry / Azure OpenAI settings (used only when LLM_PROVIDER=azure).
# ash-sharepoint benchmarked ~46 tok/s vs ~15 tok/s on other resources — 3x faster.
AZURE_OPENAI_ENDPOINT = os.getenv(
    "AZURE_OPENAI_ENDPOINT",
    "https://ash-sharepoint-integrat-resource.cognitiveservices.azure.com/",
)
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")

# One deployment for every agent role by default; override per role via
# AZURE_DEPLOYMENT_<ROLE> env vars (e.g. AZURE_DEPLOYMENT_FACTORY_AGENT).
_AZURE_DEFAULT_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1")
AZURE_DEPLOYMENTS = {
    "default": _AZURE_DEFAULT_DEPLOYMENT,
    **{
        role: os.getenv(f"AZURE_DEPLOYMENT_{role.upper()}", _AZURE_DEFAULT_DEPLOYMENT)
        for role in MODELS
    },
}

# =============================================================================
# RAG SETTINGS
# =============================================================================
RAG_CONFIG = {
    "chunk_size": 800,
    "chunk_overlap": 150,
    "top_k": 5,
    "embedding_model": "all-MiniLM-L6-v2",
    "supported_extensions": [".txt", ".md", ".pdf", ".docx"],
}

# =============================================================================
# SHIFT HANDOVER SETTINGS
# =============================================================================
SHIFT_CONFIG = {
    "shifts": {
        "morning": {"start": "06:00", "end": "14:00"},
        "afternoon": {"start": "14:00", "end": "22:00"},
        "night": {"start": "22:00", "end": "06:00"},
    },
    "handover_summary_max_tokens": 768,
}

# =============================================================================
# API SETTINGS
# =============================================================================
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "cors_origins": ["*"],  # Allow all origins in dev mode
}
