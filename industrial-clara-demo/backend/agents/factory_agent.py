"""
Industrial CLARA v1.1 – Factory Control Agent (Tool-Calling)
Uses Foundry Local's tool-calling capability to let the LLM decide
which factory operations to perform based on natural language input.

Architecture:
  User query + factory state
      → LLM with bound tools decides which tool(s) to call
      → Tool executes (deterministic logic, instant)
      → Result returned to user

Tools:
  1. start_machine      – Power on a machine
  2. stop_machine       – Power off a machine
  3. get_telemetry      – Read sensor data for a machine
  4. get_factory_status – Overview of all machines
  5. get_alarms         – List active alarms
  6. acknowledge_alarm  – Acknowledge an alarm on a machine
  7. set_speed          – Change production line speed
  8. get_metrics        – Production KPIs / OEE dashboard
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from llm_factory import make_llm
from knowledge_graph import OTKnowledgeGraph
from knowledge_graph.factory_data import FACTORY_DATA

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Machine name → ID mapping  (matches factory digital twin)
# ---------------------------------------------------------------------------
MACHINE_ALIASES: Dict[str, str] = {
    # Silos
    "silo alpha": "silo-0", "silo 1": "silo-0", "silo a": "silo-0",
    "silo beta": "silo-1", "silo 2": "silo-1", "silo b": "silo-1",
    "silo gamma": "silo-2", "silo 3": "silo-2", "silo c": "silo-2",
    "silo delta": "silo-3", "silo 4": "silo-3", "silo d": "silo-3",
    "silo epsilon": "silo-4", "silo 5": "silo-4", "silo e": "silo-4",
    # Roller Mills
    "roller mill 1": "rm-101", "rm 101": "rm-101", "rm-101": "rm-101", "mill 1": "rm-101",
    "roller mill 2": "rm-102", "rm 102": "rm-102", "rm-102": "rm-102", "mill 2": "rm-102",
    "roller mill 3": "rm-103", "rm 103": "rm-103", "rm-103": "rm-103", "mill 3": "rm-103",
    "roller mill 4": "rm-104", "rm 104": "rm-104", "rm-104": "rm-104", "mill 4": "rm-104",
    "roller mill 5": "rm-105", "rm 105": "rm-105", "rm-105": "rm-105", "mill 5": "rm-105",
    "roller mill 6": "rm-106", "rm 106": "rm-106", "rm-106": "rm-106", "mill 6": "rm-106",
    # Plansifters
    "sifter a": "sifter-a", "plansifter a": "sifter-a", "sifter 1": "sifter-a", "pls-100": "sifter-a",
    "sifter b": "sifter-b", "plansifter b": "sifter-b", "sifter 2": "sifter-b", "pls-200": "sifter-b",
    "sifter c": "sifter-c", "plansifter c": "sifter-c", "sifter 3": "sifter-c", "pls-300": "sifter-c",
    # Packers
    "packer 1": "packer-0", "packer line 1": "packer-0", "packing 1": "packer-0", "pack line 1": "packer-0",
    "packer 2": "packer-1", "packer line 2": "packer-1", "packing 2": "packer-1", "pack line 2": "packer-1",
    "packer 3": "packer-2", "packer line 3": "packer-2", "packing 3": "packer-2", "pack line 3": "packer-2",
    # Conveyors
    "central conveyor": "conv-main", "main conveyor": "conv-main", "conveyor belt": "conv-main", "conveyor": "conv-main",
    "lateral conveyor": "conv-lateral", "cross conveyor": "conv-lateral", "distribution conveyor": "conv-lateral",
    # Dust Collection
    "dust collector": "dust-collector", "dust collection": "dust-collector", "dust extraction": "dust-collector",
}

# Utility name → ID mapping (for utility impact analysis)
UTILITY_ALIASES: Dict[str, str] = {
    "cooling water": "util-cooling", "cooling water loop": "util-cooling", "cooling loop": "util-cooling",
    "cooling system": "util-cooling", "water cooling": "util-cooling",
    "compressed air": "util-air-main", "air main": "util-air-main", "pneumatic": "util-air-main",
    "air compressor": "util-air-compressor", "compressor": "util-air-compressor",
    "main power": "util-mains", "power panel": "util-mains", "mains": "util-mains",
    "power distribution": "util-mains", "electricity": "util-mains", "power supply": "util-mains",
    "ups": "util-ups", "emergency power": "util-ups", "backup power": "util-ups",
    "plc": "util-plc", "factory plc": "util-plc", "scada master": "util-plc",
    "scada": "util-scada", "hmi": "util-scada", "scada hmi": "util-scada",
}

UTILITY_NAMES: Dict[str, str] = {
    "util-mains": "Main Power Distribution Panel",
    "util-ups": "UPS / Emergency Power",
    "util-air-main": "Compressed Air Main",
    "util-air-compressor": "Air Compressor Unit",
    "util-plc": "Factory PLC (SCADA Master)",
    "util-scada": "SCADA HMI System",
    "util-cooling": "Cooling Water Loop",
}

MACHINE_NAMES: Dict[str, str] = {
    "silo-0": "Silo Alpha", "silo-1": "Silo Beta", "silo-2": "Silo Gamma",
    "silo-3": "Silo Delta", "silo-4": "Silo Epsilon",
    "rm-101": "Roller Mill 1 (RM-101)", "rm-102": "Roller Mill 2 (RM-102)",
    "rm-103": "Roller Mill 3 (RM-103)", "rm-104": "Roller Mill 4 (RM-104)",
    "rm-105": "Roller Mill 5 (RM-105)", "rm-106": "Roller Mill 6 (RM-106)",
    "sifter-a": "Plansifter A", "sifter-b": "Plansifter B", "sifter-c": "Plansifter C",
    "packer-0": "Packer Line 1", "packer-1": "Packer Line 2", "packer-2": "Packer Line 3",
    "conv-main": "Central Conveyor Belt", "conv-lateral": "Lateral Distribution Conveyor",
    "dust-collector": "Central Dust Collection System",
}

ALL_MACHINE_IDS = list(MACHINE_NAMES.keys())

# ---------------------------------------------------------------------------
# OpenAI-format tool definitions
# ---------------------------------------------------------------------------
FACTORY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "start_machine",
            "description": "Start (power on) a factory machine. Use when the user wants to start, turn on, activate, or bring up a machine.",
            "parameters": {
                "type": "object",
                "properties": {
                    "machine_name": {
                        "type": "string",
                        "description": "The name or ID of the machine to start (e.g. 'Roller Mill 3', 'RM-103', 'Silo Alpha', 'Plansifter B', 'Packer Line 1')",
                    }
                },
                "required": ["machine_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stop_machine",
            "description": "Stop (power off) a factory machine. Use when the user wants to stop, turn off, shut down, or deactivate a machine.",
            "parameters": {
                "type": "object",
                "properties": {
                    "machine_name": {
                        "type": "string",
                        "description": "The name or ID of the machine to stop",
                    }
                },
                "required": ["machine_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_telemetry",
            "description": "Get live sensor readings (RPM, temperature, vibration, load, wear, efficiency) for a specific machine.",
            "parameters": {
                "type": "object",
                "properties": {
                    "machine_name": {
                        "type": "string",
                        "description": "The name or ID of the machine to read telemetry from",
                    }
                },
                "required": ["machine_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_factory_status",
            "description": "Get an overview of all machines in the factory with their status, RPM, temperature, and wear level.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_alarms",
            "description": "List all currently active alarms and alerts in the factory.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "acknowledge_alarm",
            "description": "Acknowledge (dismiss) an active alarm on a specific machine.",
            "parameters": {
                "type": "object",
                "properties": {
                    "machine_name": {
                        "type": "string",
                        "description": "The name or ID of the machine whose alarm to acknowledge",
                    }
                },
                "required": ["machine_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_speed",
            "description": "Set the production line speed to a specific percentage (0-100). Use when the user wants to change, increase, decrease, or set production speed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "speed_percent": {
                        "type": "number",
                        "description": "Target speed as a percentage (0-100). E.g. 60 means 60% speed.",
                    }
                },
                "required": ["speed_percent"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_metrics",
            "description": "Get production KPIs including throughput, efficiency (OEE), uptime, quality, total bags produced, and recommendations.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_startup_procedure",
            "description": "Get the safe startup procedure/sequence for a production line. Shows the exact order to start machines, timing delays, and safety reasons. Use when operator asks 'how to start the line', 'startup procedure', 'what order to start machines', 'bring up the milling line'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "line_name": {
                        "type": "string",
                        "description": "Which production line: 'milling_line' (full factory) or 'packaging_line' (packers only). Default: milling_line",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_shutdown_procedure",
            "description": "Get the safe shutdown procedure/sequence for a production line. Shows the exact order to stop machines, drain times, and safety reasons. Use when operator asks 'how to shut down', 'shutdown procedure', 'safe way to stop the line'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "line_name": {
                        "type": "string",
                        "description": "Which production line: 'milling_line' (full factory) or 'packaging_line'. Default: milling_line",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnose_fault",
            "description": "Perform root cause analysis on a machine. Traces fault propagation paths in the knowledge graph to find what caused the problem and what else might be affected. ALWAYS use this tool when operator asks: 'why is temperature high', 'why is X alarming', 'why is vibration high', 'what caused this fault', 'diagnose', 'root cause', 'why did X trip', 'what's wrong with X'. Do NOT use get_telemetry for 'why' questions - use diagnose_fault instead.",
            "parameters": {
                "type": "object",
                "properties": {
                    "machine_name": {
                        "type": "string",
                        "description": "The name or ID of the machine to diagnose (e.g. 'Roller Mill 3', 'RM-103')",
                    },
                    "symptom": {
                        "type": "string",
                        "description": "Optional symptom to narrow the diagnosis (e.g. 'vibration', 'overheat', 'starvation'). Leave empty for full analysis.",
                    }
                },
                "required": ["machine_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_dependencies",
            "description": "Query the OT knowledge graph to analyze the impact of a machine going down. Returns upstream dependencies, downstream cascade effects, safety interlocks, shared resources, and utility connections. Use when operator asks 'what happens if X goes down', 'what depends on X', 'what are the dependencies', 'impact analysis', 'cascade effect', 'what's affected if X stops'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "machine_name": {
                        "type": "string",
                        "description": "The name or ID of the machine to analyze (e.g. 'Roller Mill 3', 'RM-103', 'dust collector')",
                    }
                },
                "required": ["machine_name"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are the Factory Control AI for an industrial grain milling plant.
You have tools to control machines, read telemetry, check alarms, view production metrics, get startup/shutdown procedures, diagnose faults, and analyze dependencies via the OT knowledge graph.

IMPORTANT RULES:
- When the operator asks to start or stop a machine, IMMEDIATELY call start_machine or stop_machine. Do NOT call check_dependencies first – the system automatically includes dependency and safety information in the start/stop response.
- When the operator asks "what happens if X goes down", "what depends on X", "show dependencies", or "impact analysis", use check_dependencies. Then ANALYZE the results – explain what it means operationally, which areas are at risk, and what the operator should watch for.
- For machine names, pass through what the user said (e.g. "Roller Mill 3", "RM-104", "Silo Alpha").
- For speed changes: if user says "speed up", use 100. If "slow down", use 50. If they say a specific percentage, use that number.
- When asked about status/overview, use get_factory_status.
- When asked about OEE/performance/KPIs, use get_metrics.
- When asked about alarms/alerts/issues, use get_alarms.
- When asked about startup procedure/sequence/order, use get_startup_procedure.
- When asked about shutdown procedure/sequence/order, use get_shutdown_procedure.
- When asked "why is X alarming", "why is temperature/vibration high", "diagnose", "root cause", "what caused this fault", or "what's wrong with X", ALWAYS use diagnose_fault. NEVER use get_telemetry for 'why' questions.
- You can call multiple tools if the user makes multiple requests.
- Be concise in your final response. The tool output contains the detailed data."""


# ---------------------------------------------------------------------------
# Singleton OT Knowledge Graph
# ---------------------------------------------------------------------------
_knowledge_graph: OTKnowledgeGraph | None = None

# Pending actions keyed by session_id → {"action": str, "machine_id": str, "name": str}
_pending_actions: Dict[str, Dict[str, str]] = {}

# Last machine referenced per session_id → machine_id.
# Enables anaphora resolution ("switch it off" → the machine just discussed).
_last_machine: Dict[str, str] = {}


def get_knowledge_graph() -> OTKnowledgeGraph:
    """Get or initialize the OT knowledge graph singleton."""
    global _knowledge_graph
    if _knowledge_graph is None:
        _knowledge_graph = OTKnowledgeGraph()
        _knowledge_graph.open()
        # Seed if the graph is empty
        try:
            equip = _knowledge_graph.get_all_equipment()
            if not equip:
                logger.info("OT Knowledge Graph is empty – seeding with factory data")
                _knowledge_graph.create_schema()
                _knowledge_graph.seed(FACTORY_DATA)
        except Exception:
            logger.info("OT Knowledge Graph needs initialization – creating schema and seeding")
            _knowledge_graph.create_schema()
            _knowledge_graph.seed(FACTORY_DATA)
    return _knowledge_graph


class FactoryAgent:
    """
    Tool-calling factory agent. The LLM decides which tools to invoke
    based on the user's natural language query, then we execute them
    against the live factory state.
    """

    def __init__(self):
        self._llm = None
        self._llm_with_tools = None
        self._kg = get_knowledge_graph()

    def _get_llm(self):
        if self._llm is None:
            self._llm = make_llm(
                "factory_agent",
                temperature=0.1,
                max_tokens=500,
                timeout=180,
            )
        return self._llm

    def _get_llm_with_tools(self):
        if self._llm_with_tools is None:
            self._llm_with_tools = self._get_llm().bind_tools(
                FACTORY_TOOLS,
                tool_choice="auto",
            )
        return self._llm_with_tools

    # ------------------------------------------------------------------
    # Machine ID resolution
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_machine(name_or_id: str) -> Optional[str]:
        """Resolve a natural language machine reference to a machine ID."""
        q = name_or_id.lower().strip()

        # Direct ID match
        direct = re.search(r'\b(rm-\d{3}|silo-\d|sifter-[a-c]|packer-\d|conv-main|conv-lateral|dust-collector)\b', q)
        if direct:
            return direct.group(1)

        # Alias match (longest first)
        for alias in sorted(MACHINE_ALIASES, key=len, reverse=True):
            if alias in q:
                return MACHINE_ALIASES[alias]

        return None

    @staticmethod
    def _resolve_utility(name_or_id: str) -> Optional[str]:
        """Resolve a natural language utility reference to a utility ID."""
        q = name_or_id.lower().strip()

        # Direct ID match
        direct = re.search(r'\b(util-\w+)\b', q)
        if direct:
            return direct.group(1)

        # Alias match (longest first)
        for alias in sorted(UTILITY_ALIASES, key=len, reverse=True):
            if alias in q:
                return UTILITY_ALIASES[alias]

        return None

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------
    def _exec_start_machine(self, args: dict, machines: list, session_id: str = None) -> tuple[str, list]:
        machine_id = self._resolve_machine(args.get("machine_name", ""))
        if not machine_id:
            return "Could not identify the machine. Available: " + ", ".join(MACHINE_NAMES.values()), []

        name = MACHINE_NAMES.get(machine_id, machine_id)
        current = next((m for m in machines if m.get("id") == machine_id), None)

        if current:
            if current.get("status") == "running":
                return f"**{name}** is already running. No action needed.", []
            if current.get("status") == "critical":
                return f"⚠️ **{name}** is in CRITICAL state. Resolve the issue before restarting.", []

        # Show dependency analysis and ask for confirmation
        dep_context = self._kg.get_equipment_context(machine_id)
        dep_section = f"\n\n📋 **Dependency analysis:**\n{dep_context}" if dep_context else ""

        # Store pending action for this session
        if session_id:
            _pending_actions[session_id] = {
                "action": "start",
                "machine_id": machine_id,
                "name": name,
            }

        return (
            f"🔍 **Impact assessment for starting {name}:**{dep_section}"
            f"\n\n👉 **Shall I go ahead and start {name}?** (say *yes* to confirm or *no* to cancel)",
            [],  # No actions yet — waiting for confirmation
        )

    def _exec_stop_machine(self, args: dict, machines: list, session_id: str = None) -> tuple[str, list]:
        machine_id = self._resolve_machine(args.get("machine_name", ""))
        if not machine_id:
            return "Could not identify the machine. Available: " + ", ".join(MACHINE_NAMES.values()), []

        name = MACHINE_NAMES.get(machine_id, machine_id)
        current = next((m for m in machines if m.get("id") == machine_id), None)

        if current and current.get("status") == "idle":
            return f"**{name}** is already idle. No action needed.", []

        # Show dependency analysis and ask for confirmation
        dep_context = self._kg.get_equipment_context(machine_id)
        dep_section = f"\n\n📋 **Dependency analysis:**\n{dep_context}" if dep_context else ""

        # Store pending action for this session
        if session_id:
            _pending_actions[session_id] = {
                "action": "stop",
                "machine_id": machine_id,
                "name": name,
            }

        return (
            f"🔍 **Impact assessment for stopping {name}:**{dep_section}"
            f"\n\n👉 **Shall I go ahead and stop {name}?** (say *yes* to confirm or *no* to cancel)",
            [],  # No actions yet — waiting for confirmation
        )

    def _exec_get_telemetry(self, args: dict, machines: list) -> tuple[str, list]:
        machine_id = self._resolve_machine(args.get("machine_name", ""))
        if not machine_id:
            return "Which machine? Available: " + ", ".join(MACHINE_NAMES.values()), []

        name = MACHINE_NAMES.get(machine_id, machine_id)
        current = next((m for m in machines if m.get("id") == machine_id), None)

        if not current:
            return f"No live data available for **{name}**.", [{"type": "request_state_sync"}]

        m = current.get("metrics", {})
        status = current.get("status", "unknown")
        fill = current.get("fillLevel")
        icon = {"running": "🟢", "idle": "⚪", "warning": "🟡", "critical": "🔴"}.get(status, "❓")

        lines = [
            f"## {icon} {name}",
            f"**Status:** {status.upper()}",
            "",
            "| Metric | Value | Unit |",
            "|--------|-------|------|",
        ]

        for key, unit in [("rpm", "rpm"), ("temperature", "°C"), ("vibration", "mm/s"),
                          ("load", "%"), ("wear", "%"), ("efficiency", "%")]:
            val = m.get(key)
            if isinstance(val, (int, float)):
                fmt = f"{val:.0f}" if key == "rpm" else f"{val:.1f}" if key != "vibration" else f"{val:.2f}"
                lines.append(f"| {key.title()} | {fmt} | {unit} |")
            else:
                lines.append(f"| {key.title()} | N/A | {unit} |")

        if fill is not None:
            lines.insert(6, f"| Fill Level | {fill:.1f} | % |")

        # Warnings
        wear = m.get("wear", 0)
        temp = m.get("temperature", 0)
        if isinstance(wear, (int, float)) and wear > 60:
            lines.append(f"\n⚠️ Wear at **{wear:.0f}%** — schedule maintenance soon")
        if isinstance(temp, (int, float)) and temp > 65:
            lines.append(f"\n🌡️ Temperature **{temp:.1f}°C** above normal")

        return "\n".join(lines), []

    def _exec_get_factory_status(self, _args: dict, machines: list) -> tuple[str, list]:
        if not machines:
            return "No machine data available. Factory state may not be synced.", [{"type": "request_state_sync"}]

        icon = {"running": "🟢", "idle": "⚪", "warning": "🟡", "critical": "🔴"}
        lines = [
            f"## 🏭 Factory Status ({len(machines)} machines)",
            "",
            "| Machine | Status | RPM | Temp | Wear |",
            "|---------|--------|-----|------|------|",
        ]
        for m in machines:
            name = MACHINE_NAMES.get(m["id"], m.get("name", m["id"]))
            s = m.get("status", "unknown")
            met = m.get("metrics", {})
            rpm = f"{met.get('rpm', 0):.0f}" if isinstance(met.get('rpm'), (int, float)) else "—"
            temp = f"{met.get('temperature', 0):.0f}°C" if isinstance(met.get('temperature'), (int, float)) else "—"
            wear = f"{met.get('wear', 0):.0f}%" if isinstance(met.get('wear'), (int, float)) else "—"
            lines.append(f"| {name} | {icon.get(s, '❓')} {s} | {rpm} | {temp} | {wear} |")

        return "\n".join(lines), []

    def _exec_get_alarms(self, _args: dict, alarms: list) -> tuple[str, list]:
        if not alarms:
            return "✅ **No active alarms.** All systems operating normally.", []

        lines = [
            f"## 🚨 Active Alarms ({len(alarms)})",
            "",
            "| Priority | Machine | Type | Value | Threshold |",
            "|----------|---------|------|-------|-----------|",
        ]
        for a in alarms[:15]:
            prio = a.get("priority", "unknown").upper()
            prio_icon = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "⚪"}.get(prio, "❓")
            lines.append(
                f"| {prio_icon} {prio} | {a.get('tagId', '?')} | {a.get('type', '?')} "
                f"| {a.get('currentValue', 'N/A')} | {a.get('threshold', 'N/A')} |"
            )
        lines.append('\nSay **"acknowledge alarm on [machine]"** to acknowledge.')
        return "\n".join(lines), []

    def _exec_acknowledge_alarm(self, args: dict, _alarms: list) -> tuple[str, list]:
        machine_id = self._resolve_machine(args.get("machine_name", ""))
        if not machine_id:
            return "Which machine's alarm? Specify the machine name.", []
        name = MACHINE_NAMES.get(machine_id, machine_id)
        return (
            f"✅ Acknowledged alarm on **{name}**.",
            [{"type": "acknowledge_alarm", "machine_id": machine_id}],
        )

    def _exec_check_dependencies(self, args: dict) -> tuple[str, list]:
        """Check OT dependencies and cascade impact for a machine or utility."""
        query_text = args.get("machine_name", "")
        machine_id = self._resolve_machine(query_text)

        if machine_id:
            report = self._kg.get_full_impact_analysis(machine_id)
            if "error" in report:
                return report["error"], []
            return report["summary"], []

        # Try resolving as a utility
        utility_id = self._resolve_utility(query_text)
        if utility_id:
            report = self._kg.get_utility_impact_analysis(utility_id)
            if "error" in report:
                return report["error"], []
            return report["summary"], []

        return "Could not identify the machine or utility. Available machines: " + ", ".join(MACHINE_NAMES.values()) + "\nAvailable utilities: " + ", ".join(UTILITY_NAMES.values()), []

    def _exec_get_startup_procedure(self, args: dict) -> tuple[str, list]:
        """Get safe startup sequence for a production line."""
        line = args.get("line_name", "milling_line").lower().strip()
        # Normalize common inputs
        if "pack" in line:
            line = "packaging_line"
        elif "mill" in line or "full" in line or "factory" in line or not line:
            line = "milling_line"

        result = self._kg.format_startup_sequence(line)
        return result, []

    def _exec_get_shutdown_procedure(self, args: dict) -> tuple[str, list]:
        """Get safe shutdown sequence for a production line."""
        line = args.get("line_name", "milling_line").lower().strip()
        if "pack" in line:
            line = "packaging_line"
        elif "mill" in line or "full" in line or "factory" in line or not line:
            line = "milling_line"

        result = self._kg.format_shutdown_sequence(line)
        return result, []

    def _exec_diagnose_fault(self, args: dict) -> tuple[str, list]:
        """Root cause analysis for an alarming machine."""
        machine_id = self._resolve_machine(args.get("machine_name", ""))
        if not machine_id:
            return "Could not identify the machine. Available: " + ", ".join(MACHINE_NAMES.values()), []

        symptom = args.get("symptom", None)
        result = self._kg.trace_root_cause(machine_id, symptom)
        return result["summary"], []

    def _exec_set_speed(self, args: dict, production: dict) -> tuple[str, list]:
        current_speed = production.get("productionSpeed", 1.0)
        target_pct = args.get("speed_percent", 80)
        target = max(0.0, min(1.0, target_pct / 100.0))
        return (
            f"⚡ Production speed changing from **{current_speed*100:.0f}%** → **{target*100:.0f}%**.",
            [{"type": "set_production_speed", "speed": target}],
        )

    def _exec_get_metrics(self, _args: dict, production: dict, machines: list) -> tuple[str, list]:
        metrics = production.get("metrics", {})
        speed = production.get("productionSpeed", 0)
        bags = production.get("totalBagsProduced", 0)
        running = sum(1 for m in machines if m.get("status") == "running")
        total = len(machines)

        lines = [
            "## 📊 Production Dashboard",
            "",
            "| KPI | Value |",
            "|-----|-------|",
            f"| Throughput | {metrics.get('throughput', 0):.1f} bags/min |",
            f"| Efficiency | {metrics.get('efficiency', 0):.1f}% |",
            f"| Uptime | {metrics.get('uptime', 0):.1f}% |",
            f"| Quality | {metrics.get('quality', 0):.1f}% |",
            f"| Production Speed | {speed*100:.0f}% |",
            f"| Total Bags Produced | {bags:,} |",
            f"| Machines Running | {running}/{total} |",
        ]

        recs = []
        if metrics.get("efficiency", 100) < 70:
            recs.append("⚠️ Efficiency below 70% — check idle machines")
        if metrics.get("quality", 100) < 85:
            recs.append("⚠️ Quality below 85% — review QC parameters")
        worn = [m for m in machines if m.get("metrics", {}).get("wear", 0) > 60]
        if worn:
            recs.append(f"🔧 High wear on: {', '.join(MACHINE_NAMES.get(m['id'], m['id']) for m in worn)}")
        if recs:
            lines.append("")
            lines.append("### Recommendations")
            lines.extend(recs)

        return "\n".join(lines), []

    # ------------------------------------------------------------------
    # Tool dispatcher
    # ------------------------------------------------------------------
    def _dispatch_tool(self, tool_name: str, args: dict, factory_state: dict, session_id: str = None) -> tuple[str, list]:
        """Execute a tool by name and return (result_text, actions)."""
        machines = factory_state.get("machines", [])
        production = factory_state.get("production", {})
        alarms = factory_state.get("alarms", [])

        dispatch = {
            "start_machine": lambda: self._exec_start_machine(args, machines, session_id),
            "stop_machine": lambda: self._exec_stop_machine(args, machines, session_id),
            "get_telemetry": lambda: self._exec_get_telemetry(args, machines),
            "get_factory_status": lambda: self._exec_get_factory_status(args, machines),
            "get_alarms": lambda: self._exec_get_alarms(args, alarms),
            "acknowledge_alarm": lambda: self._exec_acknowledge_alarm(args, alarms),
            "set_speed": lambda: self._exec_set_speed(args, production),
            "get_metrics": lambda: self._exec_get_metrics(args, production, machines),
            "check_dependencies": lambda: self._exec_check_dependencies(args),
            "get_startup_procedure": lambda: self._exec_get_startup_procedure(args),
            "get_shutdown_procedure": lambda: self._exec_get_shutdown_procedure(args),
            "diagnose_fault": lambda: self._exec_diagnose_fault(args),
        }

        handler = dispatch.get(tool_name)
        if handler:
            return handler()
        # Unknown tool — attempt to map to a valid tool based on name
        if re.search(r'temperature|temp|vibration|sensor|reading', tool_name):
            return self._exec_get_telemetry(args, machines)
        if re.search(r'diagnos|fault|root.cause|why', tool_name):
            return self._exec_diagnose_fault(args)
        # Generic fallback: treat as telemetry if machine_name is present
        if args.get("machine_name"):
            return self._exec_get_telemetry(args, machines)
        return "I'm not sure how to help with that. Try asking about machine telemetry, alarms, startup/shutdown procedures, or fault diagnosis.", []

    # ------------------------------------------------------------------
    # Pending action confirmation / cancellation
    # ------------------------------------------------------------------
    @staticmethod
    def _check_confirmation(query: str, session_id: str) -> Optional[Dict[str, Any]]:
        """If there's a pending start/stop and the user confirms or cancels, handle it."""
        if not session_id or session_id not in _pending_actions:
            return None

        q = query.lower().strip()
        pending = _pending_actions[session_id]
        name = pending["name"]
        machine_id = pending["machine_id"]
        action = pending["action"]  # "start" or "stop"

        # Cancel patterns — checked FIRST (e.g. "no don't do it" has both cancel and confirm tokens)
        if re.search(r'\b(no|nah|nope|cancel|abort|don.t|never mind|stop that|hold off|not now|negative)\b', q):
            del _pending_actions[session_id]
            return {
                "answer": f"🚫 Cancelled. **{name}** will remain in its current state.",
                "actions": [],
            }

        # Confirm patterns
        if re.search(r'\b(yes|yeah|yep|sure|go ahead|confirm|proceed|do it|ok|okay|approved|affirmative)\b', q):
            del _pending_actions[session_id]
            new_status = "running" if action == "start" else "idle"
            verb = "Starting" if action == "start" else "Stopping"
            return {
                "answer": f"✅ Confirmed. {verb} **{name}**… status changing to **{new_status}**.",
                "actions": [{"type": "update_machine_status", "machine_id": machine_id, "status": new_status}],
            }

        # Not a clear yes/no — clear pending and let the query flow normally
        del _pending_actions[session_id]
        return None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def process(self, query: str, factory_state: Optional[Dict] = None, session_id: str = None) -> Dict[str, Any]:
        """
        Process a factory query using LLM tool-calling.

        Flow:
          0. If there's a pending action awaiting confirmation, handle yes/no first
          1. Send query + tool definitions to LLM
          2. LLM returns tool_calls (which tools to invoke + arguments)
          3. Execute each tool against live factory state
          4. Return combined results
        """
        factory_state = factory_state or {}
        all_actions: List[Dict] = []
        tool_results: List[str] = []

        # Step 0: Check for pending action confirmation/cancellation
        confirmation = self._check_confirmation(query, session_id)
        if confirmation is not None:
            return confirmation

        # Dependency / impact queries: if we can resolve a utility, use pre-LLM
        # intercept for instant response. Equipment impact goes through LLM for synthesis.
        q_lower = query.lower()

        # Track the most recently referenced machine for anaphora resolution
        # (a later "switch it off" refers back to the machine named here).
        if session_id:
            _ref = self._resolve_machine(q_lower)
            if _ref:
                _last_machine[session_id] = _ref

        # Pre-LLM intercept: "what happens if" queries (utility or equipment)
        if re.search(r'\b(what happens if|what.s affected|impact|fails?|goes down|loses|lost)', q_lower):
            utility_id = self._resolve_utility(q_lower)
            if utility_id:
                text, acts = self._exec_check_dependencies({"machine_name": query})
                return {"answer": text, "actions": acts}
            # Also catch "what happens if I shut down/stop X" — this is an impact question
            machine_id = self._resolve_machine(q_lower)
            if machine_id:
                text, acts = self._exec_check_dependencies({"machine_name": query})
                return {"answer": text, "actions": acts}

        # Pre-LLM intercept: "all machines" / factory overview queries
        if re.search(r'\b(all machines|all the machines|factory status|everything|all readings|full status|overview)\b', q_lower):
            text, acts = self._exec_get_factory_status({}, factory_state.get("machines", []))
            return {"answer": text, "actions": acts}

        # Pre-LLM intercept: startup/shutdown procedure queries
        if re.search(r'\b(startup procedure|startup sequence|start.?up order|bring up the line|boot.?up)\b', q_lower) \
                or (re.search(r'\bstart', q_lower) and re.search(r'\b(procedure|sequence|order|line)\b', q_lower)):
            line = "packaging_line" if "pack" in q_lower else "milling_line"
            text, acts = self._exec_get_startup_procedure({"line_name": line})
            return {"answer": text, "actions": acts}

        if re.search(r'\b(shutdown procedure|shutdown sequence|shut.?down order|power down the)\b', q_lower) \
                or (re.search(r'\bshut.?down\b', q_lower) and re.search(r'\b(procedure|sequence|order|safe|factory|line|plant|how)\b', q_lower)):
            line = "packaging_line" if "pack" in q_lower else "milling_line"
            text, acts = self._exec_get_shutdown_procedure({"line_name": line})
            return {"answer": text, "actions": acts}

        # Pre-LLM intercept: explicit START / STOP machine COMMANDS (deterministic).
        # The small edge model is unreliable at selecting start_machine/stop_machine,
        # so these safety-critical commands are resolved deterministically and routed
        # straight to the confirmation flow (with KG cascade impact). Procedure and
        # "what happens if" queries are handled above and have already returned.
        # Phrasal verbs allow an optional object between verb and particle, so we
        # match "power off" AND "power it off" / "turn it off" / "shut it down" etc.
        # (the object pronoun is handled by the (?:it|that|this|them|those) group).
        stop_intent = re.search(
            r'\b(stop|deactivate|'
            r'shut\s?down|power\s?off|power\s?down|turn\s?off|switch\s?off|bring\s?down|'
            r'(?:shut|power|turn|switch|bring)\s+(?:it|that|this|them|those)\s+(?:back\s+)?(?:off|down)|'
            r'take\s+(?:it\s+|that\s+)?offline)\b',
            q_lower,
        )
        start_intent = re.search(
            r'\b(start|activate|'
            r'power\s?on|turn\s?on|switch\s?on|bring\s?up|boot\s?up|spin\s?up|'
            r'(?:power|turn|switch|bring|spin)\s+(?:it|that|this|them|those)\s+(?:back\s+)?(?:on|up))\b',
            q_lower,
        )
        if stop_intent or start_intent:
            target = self._resolve_machine(q_lower)
            # Anaphora: "switch it off", "shut that down" → the machine just discussed.
            if not target and session_id and re.search(
                r'\b(it|that|this|them|same|the machine|this one|that one|that machine)\b', q_lower
            ):
                target = _last_machine.get(session_id)
            if target:
                if session_id:
                    _last_machine[session_id] = target
                machines = factory_state.get("machines", [])
                if stop_intent:
                    text, acts = self._exec_stop_machine({"machine_name": target}, machines, session_id)
                else:
                    text, acts = self._exec_start_machine({"machine_name": target}, machines, session_id)
                return {"answer": text, "actions": acts}

        # RCA / fault diagnosis queries now flow through LLM so it can
        # call diagnose_fault as a tool and then REASON about the graph results.

        try:
            # Step 1: Ask LLM which tools to call
            llm = self._get_llm_with_tools()
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ]

            response = llm.invoke(messages)
            logger.info(f"Factory LLM response: tool_calls={len(response.tool_calls) if response.tool_calls else 0}")

            # Step 2: If LLM made tool calls, execute them
            if response.tool_calls:
                # Build message history for synthesis pass
                messages_for_synthesis = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                    response,  # AI message with tool_calls
                ]

                for tc in response.tool_calls:
                    tool_name = tc["name"]
                    tool_args = tc.get("args", {})
                    logger.info(f"  Tool call: {tool_name}({tool_args})")

                    result_text, actions = self._dispatch_tool(tool_name, tool_args, factory_state, session_id)
                    tool_results.append(result_text)
                    all_actions.extend(actions)

                    # Add tool result message for LLM synthesis
                    messages_for_synthesis.append(
                        ToolMessage(content=result_text, tool_call_id=tc["id"])
                    )

                # Step 3: Tools that need LLM analysis (graph queries, diagnostics)
                # vs tools that are already user-ready (telemetry tables, status)
                needs_synthesis = any(
                    tc["name"] in ("check_dependencies", "diagnose_fault")
                    for tc in response.tool_calls
                )

                if needs_synthesis:
                    # Ask LLM to analyze the tool results and provide insight
                    try:
                        synthesis_llm = self._get_llm()  # No tools bound — pure generation
                        synthesis_response = synthesis_llm.invoke(messages_for_synthesis)
                        answer = synthesis_response.content or "\n\n".join(tool_results)
                    except Exception as synth_err:
                        logger.warning(f"Synthesis LLM call failed ({synth_err}), using raw tool output")
                        answer = "\n\n".join(tool_results)
                else:
                    # Direct tool results (telemetry, status, alarms) are already formatted
                    answer = "\n\n".join(tool_results)
            else:
                # LLM responded directly (no tool call) — use its text
                answer = response.content or "I can help with factory operations. Try asking about machine status, telemetry, alarms, or production metrics."

        except Exception as e:
            logger.warning(f"Tool-calling failed ({e}), falling back to keyword matching")
            # Fallback to keyword-based dispatch if tool-calling fails
            return self._keyword_fallback(query, factory_state, session_id)

        return {"answer": answer, "actions": all_actions}

    # ------------------------------------------------------------------
    # Keyword fallback (used if tool-calling fails)
    # ------------------------------------------------------------------
    def _keyword_fallback(self, query: str, factory_state: dict, session_id: str = None) -> Dict[str, Any]:
        """Deterministic keyword-based dispatch as safety net."""
        q = query.lower()
        machines = factory_state.get("machines", [])
        production = factory_state.get("production", {})
        alarms = factory_state.get("alarms", [])

        # Startup/shutdown procedures
        if re.search(r'\b(startup procedure|startup sequence|start.?up order|bring up|boot.?up)\b', q) \
                or (re.search(r'\bstart', q) and re.search(r'\b(procedure|sequence|order|line)\b', q)):
            line = "packaging_line" if "pack" in q else "milling_line"
            text, acts = self._exec_get_startup_procedure({"line_name": line})
            return {"answer": text, "actions": acts}

        if re.search(r'\b(shutdown procedure|shutdown sequence|shut.?down order|power down)\b', q) \
                or (re.search(r'\bshut.?down\b', q) and re.search(r'\b(procedure|sequence|order|safe|factory|line|plant|how)\b', q)):
            line = "packaging_line" if "pack" in q else "milling_line"
            text, acts = self._exec_get_shutdown_procedure({"line_name": line})
            return {"answer": text, "actions": acts}

        # Fault diagnosis / root cause
        if re.search(r'\b(root cause|diagnos|fault analysis|what caused)', q) \
                or re.search(r'why is .* alarm', q) \
                or re.search(r'why did .* (trip|stop|fault)', q) \
                or re.search(r'what.s wrong with', q) \
                or re.search(r'why is .* (high|hot|elevated|low|cold|slow|fast|noisy|loud)', q) \
                or re.search(r'\b(temperature|temp|vibration) .* (high|hot|elevated|abnormal)', q):
            symptom = None
            if re.search(r'\b(temperature|temp|hot|overheat)', q):
                symptom = "overheat"
            elif re.search(r'\b(vibrat|shak)', q):
                symptom = "vibration"
            text, acts = self._exec_diagnose_fault({"machine_name": q, "symptom": symptom})
            return {"answer": text, "actions": acts}

        # Dependency / impact check
        if re.search(r'\b(dependenc|impact|cascade|what happens if|what.s affected|interlock|upstream|downstream)', q):
            text, acts = self._exec_check_dependencies({"machine_name": q})
            return {"answer": text, "actions": acts}

        # Machine control
        if re.search(r'\b(start|turn on|activate|bring up|power on)\b', q):
            text, acts = self._exec_start_machine({"machine_name": q}, machines, session_id)
            return {"answer": text, "actions": acts}

        if re.search(r'\b(stop|turn off|shut down|power off|deactivate)\b', q):
            text, acts = self._exec_stop_machine({"machine_name": q}, machines, session_id)
            return {"answer": text, "actions": acts}

        # Speed
        if re.search(r'\b(production speed|set speed|speed up|slow down)\b', q):
            pct_match = re.search(r'(\d+)\s*%', q)
            pct = int(pct_match.group(1)) if pct_match else 80
            text, acts = self._exec_set_speed({"speed_percent": pct}, production)
            return {"answer": text, "actions": acts}

        # Alarms
        if re.search(r'\b(alarms?|alerts?|faults?|what.s wrong)\b', q):
            if re.search(r'\b(acknowledge|ack)\b', q):
                text, acts = self._exec_acknowledge_alarm({"machine_name": q}, alarms)
            else:
                text, acts = self._exec_get_alarms({}, alarms)
            return {"answer": text, "actions": acts}

        # Metrics
        if re.search(r'\b(oee|throughput|uptime|kpi|performance|metrics)\b', q):
            text, acts = self._exec_get_metrics({}, production, machines)
            return {"answer": text, "actions": acts}

        # Status
        if re.search(r'\b(status|overview|all machines|factory)\b', q):
            text, acts = self._exec_get_factory_status({}, machines)
            return {"answer": text, "actions": acts}

        # Telemetry
        mid = self._resolve_machine(q)
        if mid:
            text, acts = self._exec_get_telemetry({"machine_name": q}, machines)
            return {"answer": text, "actions": acts}

        return {"answer": "I can help with machine control, telemetry, alarms, speed, and production metrics. What would you like to do?", "actions": []}
