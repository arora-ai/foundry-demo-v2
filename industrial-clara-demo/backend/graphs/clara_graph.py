"""
Industrial CLARA v1.0 – LangGraph Orchestration Pipeline
Routes user queries through intent classification → specialised agent → response.

Graph:
  ┌─────────┐     ┌──────────┐     ┌───────────────┐     ┌────────────┐
  │  START   │────▶│  Router  │────▶│  Agent Node   │────▶│  Compose   │──▶ END
  └─────────┘     └──────────┘     │ (SOP|Handover  │     │  Response  │
                                   │  |General)     │     └────────────┘
                                   └───────────────┘
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict

from langgraph.graph import StateGraph, END

from llm_factory import make_llm
from models.state import ClaraState
from agents.sop_agent import SOPAgent
from agents.handover_agent import ShiftHandoverAgent
from agents.general_agent import GeneralAgent
from agents.factory_agent import FactoryAgent, _pending_actions

logger = logging.getLogger(__name__)

# =============================================================================
# Singleton agent instances (initialised once, reused)
# =============================================================================
_sop_agent: SOPAgent | None = None
_handover_agent: ShiftHandoverAgent | None = None
_general_agent: GeneralAgent | None = None
_factory_agent: FactoryAgent | None = None
_router_llm: ChatOpenAI | None = None


def get_sop_agent() -> SOPAgent:
    global _sop_agent
    if _sop_agent is None:
        _sop_agent = SOPAgent()
        _sop_agent.index()
    return _sop_agent


def get_handover_agent() -> ShiftHandoverAgent:
    global _handover_agent
    if _handover_agent is None:
        _handover_agent = ShiftHandoverAgent()
    return _handover_agent


def get_general_agent() -> GeneralAgent:
    global _general_agent
    if _general_agent is None:
        _general_agent = GeneralAgent()
    return _general_agent


def get_factory_agent() -> FactoryAgent:
    global _factory_agent
    if _factory_agent is None:
        _factory_agent = FactoryAgent()
    return _factory_agent


def get_router_llm():
    global _router_llm
    if _router_llm is None:
        _router_llm = make_llm(
            "router",
            temperature=0.0,
            max_tokens=50,
            timeout=180,
        )
    return _router_llm


# =============================================================================
# Graph NODES
# =============================================================================

def route_intent(state: dict) -> dict:
    """
    Classify the user's query into one of: sop, handover, general.
    Uses keyword pre-filter first, then LLM fallback for ambiguous queries.
    """
    query = state["user_query"]
    query_lower = query.lower()

    # ── Pending-action fast path: if the session has a pending start/stop,
    #    route directly to factory so it can handle the yes/no ──
    sid = state.get("session_id")
    if sid and sid in _pending_actions:
        logger.info(f"Router (pending action) '{query[:60]}...' → factory")
        return {**state, "intent": "factory"}

    # ── Greetings / short phrases → general (avoid LLM misrouting) ──
    greeting_patterns = [
        "hey", "hi", "hello", "good morning", "good afternoon", "good evening",
        "howdy", "what's up", "sup", "yo", "thanks", "thank you", "bye", "goodbye",
    ]
    stripped = query_lower.strip().rstrip('!?.,')
    if stripped in greeting_patterns or len(stripped) <= 3:
        logger.info(f"Router (greeting) '{query[:60]}...' → general")
        return {**state, "intent": "general"}

    # ── Keyword pre-filter (fast, deterministic) ──
    sop_keywords = [
        "sop", "procedure", "step", "checklist", "how to", "how do i",
        "process for", "what are the", "what do i do", "safety protocol",
        "pre-start", "mixing", "coating", "calendaring", "slitting",
        "spill", "deviation", "ppe", "before starting", "electrode",
        "handover procedure", "shift handover sop",
    ]
    handover_keywords = [
        "end of shift", "handover briefing", "shift summary",
        "generate handover", "shift report", "my shift is ending",
        "shift log", "ending my shift", "handover now",
        "last handover", "last shift", "previous shift",
        "previous handover", "recent handover", "shift history",
    ]
    factory_keywords = [
        "start ", "stop ", "turn on", "turn off", "shut down", "activate",
        "temperature", "temp", "rpm", "vibration", "load", "wear",
        "efficiency", "telemetry", "sensor", "reading",
        "alarm", "alert", "acknowledge", "ack", "fault",
        "production speed", "line speed", "set speed", "speed up", "slow down",
        "oee", "throughput", "uptime", "kpi", "performance",
        "status", "all machines", "factory status", "what's running",
        "which machines", "machine", "silo", "roller mill", "rm-",
        "plansifter", "sifter", "packer", "fill level",
        "how are we doing", "production report", "bags produced",
        "bring up", "bring down", "power on", "power off",
        "dependency", "dependencies", "cascade", "impact",
        "what happens if", "what's affected", "interlock",
        "upstream", "downstream", "shared resource",
        "startup sequence", "startup procedure", "shutdown sequence",
        "shutdown procedure", "start-up order", "shut-down order",
        "boot up", "bring up the line", "power down the line",
        "root cause", "diagnose", "why is", "what caused",
        "fault propagation", "fault analysis", "why did",
    ]

    for kw in handover_keywords:
        if kw in query_lower:
            logger.info(f"Router (keyword) '{query[:60]}...' → handover")
            return {**state, "intent": "handover"}

    for kw in factory_keywords:
        if kw in query_lower:
            logger.info(f"Router (keyword) '{query[:60]}...' → factory")
            return {**state, "intent": "factory"}

    for kw in sop_keywords:
        if kw in query_lower:
            logger.info(f"Router (keyword) '{query[:60]}...' → sop")
            return {**state, "intent": "sop"}

    # ── LLM fallback for ambiguous queries ──
    system_prompt = (
        "You are a query classifier for a factory AI assistant.\n"
        "Classify the user's query into EXACTLY one category.\n"
        "Reply with ONLY the category word, nothing else.\n\n"
        "Categories:\n"
        "- sop: Questions about SOPs, procedures, process steps, checklists, safety protocols, "
        "documentation, how to operate machines, what to do in specific situations\n"
        "- handover: Anything about shift handover, end of shift, shift summary, "
        "briefing for next shift, shift logs, shift report\n"
        "- factory: Machine control (start/stop), telemetry readings (temperature, RPM, "
        "vibration, wear), alarms, production speed, production metrics, factory status\n"
        "- general: Everything else (greetings, general questions, factory info)\n\n"
        "Reply with ONLY one word: sop, handover, factory, or general"
    )

    llm = get_router_llm()
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ])

    raw = response.content.strip().lower()
    # Extract the intent word
    if "sop" in raw:
        intent = "sop"
    elif "handover" in raw:
        intent = "handover"
    elif "factory" in raw:
        intent = "factory"
    else:
        intent = "general"

    logger.info(f"Router classified '{query[:60]}...' → {intent}")
    return {**state, "intent": intent}


def run_sop_agent(state: dict) -> dict:
    """Retrieve from SOP knowledge base and generate structured answer."""
    agent = get_sop_agent()
    result = agent.query(state["user_query"])
    return {
        **state,
        "sop_answer": result["answer"],
        "sop_sources": result["sources"],
        "retrieved_chunks": result.get("chunks", []),
        "agent_used": "SOP Knowledge Agent",
    }


def run_handover_agent(state: dict) -> dict:
    """Generate or retrieve shift handover."""
    agent = get_handover_agent()
    query = state["user_query"].lower()

    # If asking about past/last/previous handover, return from history
    if any(kw in query for kw in ["last", "previous", "recent", "latest", "history", "past"]):
        history = agent.get_handover_history(limit=3)
        if history:
            latest = history[0]
            summary = latest["summary"]
            if len(history) > 1:
                summary += (
                    "\n\n---\n"
                    f"📁 *{len(history)} handover(s) on record. "
                    f"Most recent: {latest['shift']} shift by {latest['operator']} "
                    f"({latest['generated_at'][:16]})*"
                )
            return {
                **state,
                "handover_summary": summary,
                "shift_logs": [],
                "agent_used": "Shift Handover Agent",
            }

    # Otherwise generate a new handover with current logs
    result = agent.generate_handover(
        operator_name="Current Operator",
        shift="morning",
        zone="all",
        extra_notes=state["user_query"],
    )
    return {
        **state,
        "handover_summary": result["summary"],
        "shift_logs": [],
        "agent_used": "Shift Handover Agent",
    }


def run_general_agent(state: dict) -> dict:
    """Handle general factory conversation."""
    agent = get_general_agent()
    result = agent.answer(state["user_query"])
    return {
        **state,
        "general_answer": result["answer"],
        "agent_used": "General Agent",
    }


def run_factory_agent(state: dict) -> dict:
    """Handle machine control, telemetry, alarms, and production queries."""
    agent = get_factory_agent()
    result = agent.process(state["user_query"], state.get("factory_state"), session_id=state.get("session_id"))
    return {
        **state,
        "factory_answer": result["answer"],
        "factory_actions": result.get("actions", []),
        "agent_used": "Factory Control Agent",
    }


def compose_response(state: dict) -> dict:
    """Pick the right agent output and set final_response."""
    intent = state["intent"]

    if intent == "sop":
        answer = state.get("sop_answer", "")
        sources = state.get("sop_sources", [])
        source_line = f"\n\n📄 Sources: {', '.join(sources)}" if sources else ""
        final = answer + source_line
    elif intent == "handover":
        final = state.get("handover_summary", "")
    elif intent == "factory":
        final = state.get("factory_answer", "")
    else:
        final = state.get("general_answer", "")

    metadata = {
        "intent": intent,
        "sources": state.get("sop_sources", []),
        "chunks": state.get("retrieved_chunks", []),
        "actions": state.get("factory_actions", []),
    }

    return {**state, "final_response": final, "metadata": metadata}


# =============================================================================
# Conditional edge: route to the right agent
# =============================================================================

def select_agent(state: dict) -> str:
    intent = state.get("intent", "general")
    if intent == "sop":
        return "sop_agent"
    elif intent == "handover":
        return "handover_agent"
    elif intent == "factory":
        return "factory_agent"
    else:
        return "general_agent"


# =============================================================================
# Build the graph
# =============================================================================

def build_clara_graph() -> Any:
    """
    Construct the LangGraph workflow for Industrial CLARA.

    Flow:
      router → (conditional) → sop_agent | handover_agent | general_agent → compose → END
    """
    graph = StateGraph(dict)

    # Add nodes
    graph.add_node("router", route_intent)
    graph.add_node("sop_agent", run_sop_agent)
    graph.add_node("handover_agent", run_handover_agent)
    graph.add_node("factory_agent", run_factory_agent)
    graph.add_node("general_agent", run_general_agent)
    graph.add_node("compose", compose_response)

    # Entry
    graph.set_entry_point("router")

    # Conditional routing after intent classification
    graph.add_conditional_edges(
        "router",
        select_agent,
        {
            "sop_agent": "sop_agent",
            "handover_agent": "handover_agent",
            "factory_agent": "factory_agent",
            "general_agent": "general_agent",
        },
    )

    # All agents → compose → END
    graph.add_edge("sop_agent", "compose")
    graph.add_edge("handover_agent", "compose")
    graph.add_edge("factory_agent", "compose")
    graph.add_edge("general_agent", "compose")
    graph.add_edge("compose", END)

    return graph.compile()


# =============================================================================
# Convenience runner
# =============================================================================

_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_clara_graph()
        logger.info("LangGraph compiled ✓")
    return _compiled_graph


def run_clara(user_query: str, factory_state: Dict = None, session_id: str = None) -> Dict[str, Any]:
    """
    Main entry point: takes a user query, runs through the LangGraph pipeline,
    returns { response, agent, sources, actions, processing_time }.
    """
    start = time.time()

    initial_state = {
        "messages": [],
        "user_query": user_query,
        "intent": "unknown",
        "factory_state": factory_state,
        "session_id": session_id,
        "retrieved_chunks": [],
        "sop_answer": "",
        "sop_sources": [],
        "handover_summary": "",
        "shift_logs": [],
        "factory_answer": "",
        "factory_actions": [],
        "general_answer": "",
        "final_response": "",
        "agent_used": "",
        "metadata": {},
    }

    graph = get_graph()
    result = graph.invoke(initial_state)

    elapsed = time.time() - start
    logger.info(f"CLARA pipeline completed in {elapsed:.2f}s → {result['agent_used']}")

    return {
        "response": result["final_response"],
        "agent": result["agent_used"],
        "sources": result.get("sop_sources", []),
        "actions": result.get("factory_actions", []),
        "processing_time": round(elapsed, 3),
        "metadata": result.get("metadata", {}),
    }
