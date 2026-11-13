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
FOUNDRY_ENDPOINT = os.getenv("FOUNDRY_ENDPOINT", "http://127.0.0.1:64023/v1")

# Toggle: set to "npu" to use NPU-accelerated model, "cpu" for original CPU model
DEVICE_MODE = os.getenv("CLARA_DEVICE", "cpu")  # "cpu" | "npu"

_MODEL_PROFILES = {
    "cpu": "qwen2.5-0.5b-instruct-generic-cpu:4",
    "npu": "qwen2.5-7b-instruct-qnn-npu:2",
}
_ACTIVE_MODEL = _MODEL_PROFILES.get(DEVICE_MODE, _MODEL_PROFILES["cpu"])

# Model assignments  (use aliases that are currently loaded in Foundry Local)
MODELS = {
    "router": _ACTIVE_MODEL,
    "sop_agent": _ACTIVE_MODEL,
    "handover_agent": _ACTIVE_MODEL,
    "general_agent": _ACTIVE_MODEL,
    "factory_agent": _ACTIVE_MODEL,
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
    "handover_summary_max_tokens": 1024,
}

# =============================================================================
# API SETTINGS
# =============================================================================
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "cors_origins": ["*"],  # Allow all origins in dev mode
}
