"""
Industrial CLARA v1.0 – FastAPI Backend
Exposes the LangGraph pipeline + shift handover endpoints to the Industrial CLARA frontend.
"""
from __future__ import annotations

import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import List

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import API_CONFIG
from models.state import (
    ChatRequest,
    ChatResponse,
    ShiftHandoverRequest,
    ShiftHandoverResponse,
    ShiftLogEntry,
)
from graphs.clara_graph import run_clara, get_handover_agent

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("clara-api")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Industrial CLARA v1.0",
    description="Edge-first AI workforce companion – powered by Foundry Local + LangGraph",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session storage (in-memory for v1)
_sessions: dict[str, list[dict]] = {}


@app.on_event("startup")
async def _warm_llm() -> None:
    """Pre-fetch the Azure token (if in azure mode) so the first chat is fast."""
    try:
        import llm_factory
        llm_factory.prewarm()
    except Exception as e:  # never block startup on warm-up
        logger.warning(f"LLM warm-up skipped: {e}")


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok", "service": "industrial-clara-v1"}


# ---------------------------------------------------------------------------
# Chat  (main endpoint – drives LangGraph)
# ---------------------------------------------------------------------------
@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to Industrial CLARA.
    Automatically routes to SOP, Handover, or General agent via LangGraph.
    """
    session_id = request.session_id or str(uuid.uuid4())

    logger.info(f"[{session_id[:8]}] 💬 {request.message[:80]}")

    try:
        result = run_clara(request.message, factory_state=request.factory_state, session_id=session_id)
    except Exception as e:
        logger.exception("CLARA pipeline error")
        raise HTTPException(status_code=500, detail=str(e))

    # Store in session history
    _sessions.setdefault(session_id, []).append(
        {"role": "user", "content": request.message}
    )
    _sessions[session_id].append(
        {"role": "assistant", "content": result["response"]}
    )

    return ChatResponse(
        response=result["response"],
        agent=result["agent"],
        sources=result.get("sources", []),
        actions=result.get("actions", []),
        processing_time=result.get("processing_time", 0),
        session_id=session_id,
    )


# ---------------------------------------------------------------------------
# Shift Handover endpoints
# ---------------------------------------------------------------------------
@app.post("/api/handover/log")
async def add_shift_log(entry: ShiftLogEntry, shift: str = "morning", zone: str = "all"):
    """Add a single event to the current shift log."""
    agent = get_handover_agent()
    count = agent.add_log(shift, zone, entry)
    return {"status": "logged", "total_logs": count, "entry_id": entry.id}


@app.get("/api/handover/logs")
async def get_shift_logs(shift: str = "morning", zone: str = "all"):
    """Retrieve all shift logs for the given shift/zone."""
    agent = get_handover_agent()
    logs = agent.get_logs(shift, zone)
    return {
        "shift": shift,
        "zone": zone,
        "count": len(logs),
        "logs": [log.model_dump() for log in logs],
    }


@app.post("/api/handover/generate", response_model=ShiftHandoverResponse)
async def generate_handover(request: ShiftHandoverRequest):
    """
    Generate an AI-summarised shift handover briefing.
    Call this when the operator ends their shift.
    """
    agent = get_handover_agent()

    # If caller provided inline logs, add them first
    for log_entry in request.logs:
        agent.add_log(request.shift, request.zone, log_entry)

    result = agent.generate_handover(
        operator_name=request.operator_name,
        shift=request.shift,
        zone=request.zone,
        extra_notes=request.notes,
    )

    return ShiftHandoverResponse(
        summary=result["summary"],
        shift=result["shift"],
        zone=result["zone"],
        operator=result["operator"],
        generated_at=result["generated_at"],
        log_count=result["log_count"],
        key_issues=result["key_issues"],
    )


@app.delete("/api/handover/logs")
async def clear_shift_logs(shift: str = "morning", zone: str = "all"):
    """Clear all logs for a shift/zone (post-handover cleanup)."""
    agent = get_handover_agent()
    agent.clear_logs(shift, zone)
    return {"status": "cleared", "shift": shift, "zone": zone}


@app.get("/api/handover/history")
async def get_handover_history(limit: int = 5):
    """Retrieve recent completed handover summaries."""
    agent = get_handover_agent()
    history = agent.get_handover_history(limit=limit)
    return {"count": len(history), "handovers": history}


# ---------------------------------------------------------------------------
# Session history
# ---------------------------------------------------------------------------
@app.get("/api/session/{session_id}")
async def get_session(session_id: str):
    """Retrieve conversation history for a session."""
    history = _sessions.get(session_id, [])
    return {"session_id": session_id, "messages": history}


# ---------------------------------------------------------------------------
# Static frontend  (container builds copy the Vite output next to the backend;
# in local dev the Vite server proxies /api instead and this mount is skipped)
# ---------------------------------------------------------------------------
_STATIC_DIR = Path(
    os.getenv("CLARA_STATIC_DIR", str(Path(__file__).resolve().parent.parent / "static"))
)
if _STATIC_DIR.is_dir():
    # Mounted last so every /api route above still wins the match.
    app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="frontend")
    logger.info(f"Serving frontend from {_STATIC_DIR}")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logger.info("🏭 Starting Industrial CLARA v1.0 API server...")
    uvicorn.run(
        "api.server:app",
        host="127.0.0.1",
        port=API_CONFIG["port"],
        reload=False,
    )
