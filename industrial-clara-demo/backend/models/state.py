"""
Industrial CLARA v1.0 - Shared state models for LangGraph
"""
from __future__ import annotations
from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field
from datetime import datetime
import uuid


# =============================================================================
# Graph State  (passed between every LangGraph node)
# =============================================================================
class ClaraState(BaseModel):
    """Shared state flowing through the LangGraph pipeline."""

    # --- conversation ---
    messages: List[Dict[str, str]] = Field(default_factory=list)
    user_query: str = ""

    # --- routing ---
    intent: Literal["sop", "handover", "factory", "general", "unknown"] = "unknown"

    # --- factory state context (sent from frontend) ---
    factory_state: Optional[Dict[str, Any]] = None

    # --- SOP agent outputs ---
    retrieved_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    sop_answer: str = ""
    sop_sources: List[str] = Field(default_factory=list)

    # --- Handover agent outputs ---
    handover_summary: str = ""
    shift_logs: List[Dict[str, Any]] = Field(default_factory=list)

    # --- Factory agent outputs ---
    factory_answer: str = ""
    factory_actions: List[Dict[str, Any]] = Field(default_factory=list)

    # --- General agent ---
    general_answer: str = ""

    # --- final ---
    final_response: str = ""
    agent_used: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


# =============================================================================
# API request / response
# =============================================================================
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    factory_state: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    response: str
    agent: str
    sources: List[str] = Field(default_factory=list)
    actions: List[Dict[str, Any]] = Field(default_factory=list)
    processing_time: float = 0.0
    session_id: str = ""


# =============================================================================
# Shift Handover models
# =============================================================================
class ShiftLogEntry(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: datetime = Field(default_factory=datetime.now)
    operator: str = ""
    zone: str = ""
    category: Literal["production", "quality", "safety", "maintenance", "general"] = "general"
    description: str = ""
    severity: Literal["info", "warning", "critical"] = "info"
    resolved: bool = False


class ShiftHandoverRequest(BaseModel):
    operator_name: str
    zone: str = "all"
    shift: Literal["morning", "afternoon", "night"] = "morning"
    logs: List[ShiftLogEntry] = Field(default_factory=list)
    notes: str = ""


class ShiftHandoverResponse(BaseModel):
    summary: str
    shift: str
    zone: str
    operator: str
    generated_at: str
    log_count: int = 0
    key_issues: List[str] = Field(default_factory=list)
