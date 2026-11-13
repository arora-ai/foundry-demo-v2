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

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from config import FOUNDRY_ENDPOINT, MODELS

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
    "sifter a": "sifter-a", "plansifter a": "sifter-a", "sifter 1": "sifter-a",
    "sifter b": "sifter-b", "plansifter b": "sifter-b", "sifter 2": "sifter-b",
    "sifter c": "sifter-c", "plansifter c": "sifter-c", "sifter 3": "sifter-c",
    # Packers
    "packer 1": "packer-0", "packer line 1": "packer-0", "packing 1": "packer-0",
    "packer 2": "packer-1", "packer line 2": "packer-1", "packing 2": "packer-1",
    "packer 3": "packer-2", "packer line 3": "packer-2", "packing 3": "packer-2",
}

MACHINE_NAMES: Dict[str, str] = {
    "silo-0": "Silo Alpha", "silo-1": "Silo Beta", "silo-2": "Silo Gamma",
    "silo-3": "Silo Delta", "silo-4": "Silo Epsilon",
    "rm-101": "Roller Mill 1 (RM-101)", "rm-102": "Roller Mill 2 (RM-102)",
    "rm-103": "Roller Mill 3 (RM-103)", "rm-104": "Roller Mill 4 (RM-104)",
    "rm-105": "Roller Mill 5 (RM-105)", "rm-106": "Roller Mill 6 (RM-106)",
    "sifter-a": "Plansifter A", "sifter-b": "Plansifter B", "sifter-c": "Plansifter C",
    "packer-0": "Packer Line 1", "packer-1": "Packer Line 2", "packer-2": "Packer Line 3",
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
]

SYSTEM_PROMPT = """You are the Factory Control AI for an industrial plant.
You have tools to control machines, read telemetry, check alarms, and view production metrics.

IMPORTANT RULES:
- Always use the appropriate tool to answer factory-related questions.
- For machine names, pass through what the user said (e.g. "Roller Mill 3", "RM-104", "Silo Alpha").
- For speed changes: if user says "speed up", use 100. If "slow down", use 50. If they say a specific percentage, use that number.
- When asked about status/overview, use get_factory_status.
- When asked about OEE/performance/KPIs, use get_metrics.
- When asked about alarms/alerts/issues, use get_alarms.
- You can call multiple tools if the user makes multiple requests.
- Be concise in your final response. The tool output contains the detailed data."""


class FactoryAgent:
    """
    Tool-calling factory agent. The LLM decides which tools to invoke
    based on the user's natural language query, then we execute them
    against the live factory state.
    """

    def __init__(self):
        self._llm = None
        self._llm_with_tools = None

    def _get_llm(self):
        if self._llm is None:
            self._llm = ChatOpenAI(
                base_url=FOUNDRY_ENDPOINT,
                api_key="not-needed",
                model=MODELS.get("factory_agent", MODELS["general_agent"]),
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
        direct = re.search(r'\b(rm-\d{3}|silo-\d|sifter-[a-c]|packer-\d)\b', q)
        if direct:
            return direct.group(1)

        # Alias match (longest first)
        for alias in sorted(MACHINE_ALIASES, key=len, reverse=True):
            if alias in q:
                return MACHINE_ALIASES[alias]

        return None

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------
    def _exec_start_machine(self, args: dict, machines: list) -> tuple[str, list]:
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

        return (
            f"🔧 Starting **{name}**... Status changing to **running**.",
            [{"type": "update_machine_status", "machine_id": machine_id, "status": "running"}],
        )

    def _exec_stop_machine(self, args: dict, machines: list) -> tuple[str, list]:
        machine_id = self._resolve_machine(args.get("machine_name", ""))
        if not machine_id:
            return "Could not identify the machine. Available: " + ", ".join(MACHINE_NAMES.values()), []

        name = MACHINE_NAMES.get(machine_id, machine_id)
        current = next((m for m in machines if m.get("id") == machine_id), None)

        if current and current.get("status") == "idle":
            return f"**{name}** is already idle. No action needed.", []

        return (
            f"🔧 Stopping **{name}**... Status changing to **idle**.",
            [{"type": "update_machine_status", "machine_id": machine_id, "status": "idle"}],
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
    def _dispatch_tool(self, tool_name: str, args: dict, factory_state: dict) -> tuple[str, list]:
        """Execute a tool by name and return (result_text, actions)."""
        machines = factory_state.get("machines", [])
        production = factory_state.get("production", {})
        alarms = factory_state.get("alarms", [])

        dispatch = {
            "start_machine": lambda: self._exec_start_machine(args, machines),
            "stop_machine": lambda: self._exec_stop_machine(args, machines),
            "get_telemetry": lambda: self._exec_get_telemetry(args, machines),
            "get_factory_status": lambda: self._exec_get_factory_status(args, machines),
            "get_alarms": lambda: self._exec_get_alarms(args, alarms),
            "acknowledge_alarm": lambda: self._exec_acknowledge_alarm(args, alarms),
            "set_speed": lambda: self._exec_set_speed(args, production),
            "get_metrics": lambda: self._exec_get_metrics(args, production, machines),
        }

        handler = dispatch.get(tool_name)
        if handler:
            return handler()
        return f"Unknown tool: {tool_name}", []

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def process(self, query: str, factory_state: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Process a factory query using LLM tool-calling.

        Flow:
          1. Send query + tool definitions to LLM
          2. LLM returns tool_calls (which tools to invoke + arguments)
          3. Execute each tool against live factory state
          4. Return combined results
        """
        factory_state = factory_state or {}
        all_actions: List[Dict] = []
        tool_results: List[str] = []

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
                for tc in response.tool_calls:
                    tool_name = tc["name"]
                    tool_args = tc.get("args", {})
                    logger.info(f"  Tool call: {tool_name}({tool_args})")

                    result_text, actions = self._dispatch_tool(tool_name, tool_args, factory_state)
                    tool_results.append(result_text)
                    all_actions.extend(actions)

                # Combine all tool results
                answer = "\n\n".join(tool_results)
            else:
                # LLM responded directly (no tool call) — use its text
                answer = response.content or "I can help with factory operations. Try asking about machine status, telemetry, alarms, or production metrics."
                # Sanitize: if the LLM emitted raw <tool_call> XML instead of
                # using the proper tool-calling API, strip it out and fallback
                if "<tool_call>" in answer or "</tool_call>" in answer:
                    logger.warning("LLM emitted raw <tool_call> text, falling back to keyword dispatch")
                    return self._keyword_fallback(query, factory_state)

        except Exception as e:
            logger.warning(f"Tool-calling failed ({e}), falling back to keyword matching")
            # Fallback to keyword-based dispatch if tool-calling fails
            return self._keyword_fallback(query, factory_state)

        return {"answer": answer, "actions": all_actions}

    # ------------------------------------------------------------------
    # Keyword fallback (used if tool-calling fails)
    # ------------------------------------------------------------------
    def _keyword_fallback(self, query: str, factory_state: dict) -> Dict[str, Any]:
        """Deterministic keyword-based dispatch as safety net."""
        q = query.lower()
        machines = factory_state.get("machines", [])
        production = factory_state.get("production", {})
        alarms = factory_state.get("alarms", [])

        # Machine control
        if re.search(r'\b(start|turn on|activate|bring up|power on)\b', q):
            text, acts = self._exec_start_machine({"machine_name": q}, machines)
            return {"answer": text, "actions": acts}

        if re.search(r'\b(stop|turn off|shut down|power off|deactivate)\b', q):
            text, acts = self._exec_stop_machine({"machine_name": q}, machines)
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
