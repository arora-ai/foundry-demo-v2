"""
Configuration for Foundry Local Multi-Agent System
"""
import os
from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================
BASE_DIR = Path(__file__).parent
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base" / "documents"
VECTOR_STORE_DIR = BASE_DIR / "knowledge_base" / "vector_store"

# Ensure directories exist
KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# FOUNDRY LOCAL SETTINGS
# =============================================================================
FOUNDRY_CONFIG = {
    # Orchestrator model (must support tool-calling)
    "orchestrator_model": "qwen2.5-7b",
    
    # Child agent models
    "rag_agent_model": "phi-3-mini-4k",
    "network_agent_model": "phi-3-mini-4k",
    "general_agent_model": "phi-3-mini-4k",
    
    # Default settings
    "temperature": 0.7,
    "max_tokens": 2048,
}

# =============================================================================
# RAG SETTINGS
# =============================================================================
RAG_CONFIG = {
    # Chunking
    "chunk_size": 1000,
    "chunk_overlap": 200,
    
    # Retrieval
    "top_k": 5,
    "similarity_threshold": 0.5,
    
    # Embeddings (local model)
    "embedding_model": "all-MiniLM-L6-v2",
    
    # Supported file extensions
    "supported_extensions": [".txt", ".md", ".pdf", ".json", ".docx"],
}

# =============================================================================
# NETWORK AGENT SETTINGS
# =============================================================================
NETWORK_CONFIG = {
    # Default timeout for HTTP requests (seconds)
    "timeout": 30,
    
    # Retry settings
    "max_retries": 3,
    "retry_delay": 1,
    
    # Allowed domains/IPs for internal network access
    # Add your internal API endpoints here
    "allowed_endpoints": [
        "http://localhost:*",
        "http://127.0.0.1:*",
        "https://internal-api.company.local/*",
        # Add more internal endpoints as needed
    ],
    
    # Sample internal API endpoints (configure for your environment)
    "api_endpoints": {
        "user_service": os.getenv("USER_SERVICE_URL", "http://localhost:8001"),
        "data_service": os.getenv("DATA_SERVICE_URL", "http://localhost:8002"),
        "inventory_service": os.getenv("INVENTORY_SERVICE_URL", "http://localhost:8003"),
    },
    
    # Headers for internal API calls
    "default_headers": {
        "Content-Type": "application/json",
        "X-Internal-Request": "true",
    }
}

# =============================================================================
# INTENT DEFINITIONS
# =============================================================================
INTENTS = {
    "rag_search": {
        "description": "Search through local documents and knowledge base",
        "keywords": ["search", "find", "document", "knowledge", "information", "what do we have", "look up"],
        "agent": "rag_agent"
    },
    "network_call": {
        "description": "Make API calls to internal services",
        "keywords": ["fetch", "api", "service", "get data", "call", "endpoint", "internal"],
        "agent": "network_agent"
    },
    "general_chat": {
        "description": "General conversation, analysis, or reasoning",
        "keywords": ["explain", "summarize", "analyze", "help", "what is", "how to"],
        "agent": "general_agent"
    }
}

# =============================================================================
# LOGGING
# =============================================================================
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "show_agent_thoughts": True,  # Show agent reasoning in output
}
