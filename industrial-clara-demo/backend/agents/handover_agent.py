"""
Industrial CLARA v1.0 – Shift Handover Agent
Manages shift log collection and generates AI-summarised handover briefings
for the incoming shift crew.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List

from config import SHIFT_CONFIG
from models.state import ShiftLogEntry
from agents.text_utils import collapse_repetition
from llm_factory import make_llm

logger = logging.getLogger(__name__)


class ShiftHandoverAgent:
    """
    Two-phase shift handover flow:
      1. **Log collection** – operators add events during their shift.
      2. **Handover generation** – at shift end, CLARA summarises everything
         into a structured briefing for the next crew.
    """

    def __init__(self):
        self._llm = None
        # In-memory shift logs keyed by (shift, zone)
        self._logs: Dict[str, List[ShiftLogEntry]] = {}
        # Completed handover summaries (most recent first)
        self._handover_history: List[Dict[str, Any]] = []
        # Seed historical data on startup
        self._seed_historical_data()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get_llm(self):
        if self._llm is None:
            self._llm = make_llm(
                "handover_agent",
                temperature=0.4,
                max_tokens=SHIFT_CONFIG["handover_summary_max_tokens"],
                timeout=180,
                # Discourage the repetition loops the small edge model is prone to.
                model_kwargs={"frequency_penalty": 0.4, "presence_penalty": 0.3},
            )
        return self._llm

    @staticmethod
    def _bucket_key(shift: str, zone: str) -> str:
        today = datetime.now().strftime("%Y-%m-%d")
        return f"{today}|{shift}|{zone}"

    # ------------------------------------------------------------------
    # Log management
    # ------------------------------------------------------------------

    def add_log(self, shift: str, zone: str, entry: ShiftLogEntry) -> int:
        """Append a log entry. Returns total log count for this bucket."""
        key = self._bucket_key(shift, zone)
        self._logs.setdefault(key, []).append(entry)
        logger.info(f"Shift log added → {key} ({len(self._logs[key])} total)")
        return len(self._logs[key])

    def get_logs(self, shift: str, zone: str) -> List[ShiftLogEntry]:
        key = self._bucket_key(shift, zone)
        return self._logs.get(key, [])

    def clear_logs(self, shift: str, zone: str) -> None:
        key = self._bucket_key(shift, zone)
        self._logs.pop(key, None)

    def get_handover_history(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Return the most recent completed handover summaries."""
        return self._handover_history[:limit]

    # ------------------------------------------------------------------
    # Historical seed data
    # ------------------------------------------------------------------

    def _seed_historical_data(self):
        """Pre-populate with realistic past shift handovers for demo purposes."""
        now = datetime.now()

        # ── Yesterday Night Shift (22:00 – 06:00) ──
        yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        night_key = f"{yesterday}|night|all"
        self._logs[night_key] = [
            ShiftLogEntry(
                id="seed-n1", timestamp=datetime.fromisoformat(f"{yesterday}T23:15:00"),
                operator="Mike Chen", zone="Milling", category="maintenance",
                description="Roller Mill 4 (RM-104) vibration sensor reading 3.2 mm/s — above normal threshold of 2.5. Scheduled bearing inspection for morning shift.",
                severity="warning", resolved=False,
            ),
            ShiftLogEntry(
                id="seed-n2", timestamp=datetime.fromisoformat(f"{yesterday}T23:45:00"),
                operator="Mike Chen", zone="Storage", category="production",
                description="Silo Alpha fill level reached 92%. Reduced intake rate to prevent overflow. Packer Line 1 throughput increased to compensate.",
                severity="info", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-n3", timestamp=datetime.now().replace(hour=1, minute=30) - timedelta(days=1 if now.hour >= 6 else 0),
                operator="Sarah Kim", zone="Packing", category="quality",
                description="Packer Line 2 weight variance detected — 3 bags rejected (underweight by 0.8kg). Recalibrated load cell. QC check passed after recalibration.",
                severity="warning", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-n4", timestamp=datetime.now().replace(hour=3, minute=10) - timedelta(days=1 if now.hour >= 6 else 0),
                operator="Sarah Kim", zone="Sifting", category="safety",
                description="Plansifter B emergency stop triggered by dust accumulation sensor. Cleaned filter housing and restarted. Area ventilation verified at 98% capacity.",
                severity="critical", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-n5", timestamp=datetime.now().replace(hour=5, minute=0) - timedelta(days=1 if now.hour >= 6 else 0),
                operator="Mike Chen", zone="Milling", category="production",
                description="Overall night shift production: 847 bags. Efficiency at 78% (below target of 85%) due to RM-104 vibration issue limiting speed to 80%.",
                severity="info", resolved=False,
            ),
        ]

        self._handover_history.append({
            "summary": (
                "─────────────────────────────\n"
                "📋 SHIFT HANDOVER BRIEFING\n"
                f"Shift: Night shift (22:00 – 06:00)\n"
                f"Zone: All\n"
                f"Outgoing Operator: Mike Chen\n"
                f"Generated: {yesterday} 05:45\n"
                "─────────────────────────────\n\n"
                "🔑 KEY ISSUES\n"
                "- RM-104 vibration at 3.2 mm/s (threshold: 2.5) — bearing inspection needed\n"
                "- Night shift efficiency 78%, below 85% target due to RM-104 speed limitation\n\n"
                "📊 SHIFT SUMMARY\n"
                "Night shift operated with 5 machines across 4 zones. Silo Alpha hit 92% fill "
                "level early in shift; intake was throttled and Packer Line 1 output was increased "
                "to compensate — fill level stabilised at 85% by 02:00.\n\n"
                "Plansifter B had an emergency stop at 03:10 due to dust accumulation. The filter "
                "housing was cleaned and the unit restarted within 25 minutes. Ventilation verified normal. "
                "Packer Line 2 had a brief weight variance issue — 3 bags rejected before recalibration resolved it.\n\n"
                "⚠️ PENDING ACTIONS\n"
                "1. Inspect RM-104 bearings — vibration trending upward (3.2 mm/s)\n"
                "2. Monitor Silo Alpha fill level — was at 92%, now 85%\n"
                "3. Verify Plansifter B dust filters are fully clean after emergency stop\n\n"
                "✅ RESOLVED DURING SHIFT\n"
                "- Silo Alpha overflow risk — intake throttled, level stabilised\n"
                "- Packer Line 2 weight variance — load cell recalibrated, QC passed\n"
                "- Plansifter B emergency stop — filter cleaned, restarted, ventilation OK\n\n"
                "💡 RECOMMENDATIONS\n"
                "- Schedule preventive maintenance for RM-104 within 24 hours\n"
                "- Consider running Plansifter B at reduced speed until filter condition confirmed\n"
                "- Target morning shift to recover efficiency gap — aim for 90%+ with all mills at full speed"
            ),
            "shift": "night",
            "zone": "all",
            "operator": "Mike Chen",
            "generated_at": f"{yesterday}T05:45:00",
            "log_count": 5,
            "key_issues": [
                "RM-104 vibration at 3.2 mm/s — bearing inspection needed",
                "Night shift efficiency 78%, below 85% target",
            ],
        })

        # ── Yesterday Morning Shift (06:00 – 14:00) ──
        morning_key = f"{yesterday}|morning|all"
        self._logs[morning_key] = [
            ShiftLogEntry(
                id="seed-m1", timestamp=datetime.fromisoformat(f"{yesterday}T06:30:00"),
                operator="Raj Patel", zone="Milling", category="maintenance",
                description="RM-104 bearing inspection completed. Found early-stage wear on drive-side bearing. Replaced bearing and test-ran at full speed — vibration now 1.8 mm/s (normal).",
                severity="warning", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-m2", timestamp=datetime.fromisoformat(f"{yesterday}T07:15:00"),
                operator="Raj Patel", zone="All", category="production",
                description="All 6 roller mills running at 100% speed after RM-104 repair. Production rate normalised at 38 bags/min.",
                severity="info", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-m3", timestamp=datetime.fromisoformat(f"{yesterday}T09:00:00"),
                operator="Lisa Wong", zone="Storage", category="safety",
                description="Forklift #2 proximity sensor malfunction — near-miss incident in loading bay. Forklift taken out of service. Maintenance dispatched.",
                severity="critical", resolved=False,
            ),
            ShiftLogEntry(
                id="seed-m4", timestamp=datetime.fromisoformat(f"{yesterday}T10:30:00"),
                operator="Lisa Wong", zone="Storage", category="maintenance",
                description="Forklift #2 proximity sensor replaced. Tested with 10 approach cycles — all clear. Back in service.",
                severity="warning", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-m5", timestamp=datetime.fromisoformat(f"{yesterday}T12:00:00"),
                operator="Raj Patel", zone="Sifting", category="quality",
                description="Plansifter A mesh screen showing 8% particle bypass. Replaced screen and re-ran quality test — bypass now 0.3% (within spec).",
                severity="warning", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-m6", timestamp=datetime.fromisoformat(f"{yesterday}T13:30:00"),
                operator="Raj Patel", zone="All", category="production",
                description="Morning shift total: 1,247 bags. Efficiency 91.3%. Quality 98.2%. All pending issues from night shift resolved.",
                severity="info", resolved=True,
            ),
        ]

        self._handover_history.insert(0, {
            "summary": (
                "─────────────────────────────\n"
                "📋 SHIFT HANDOVER BRIEFING\n"
                f"Shift: Morning shift (06:00 – 14:00)\n"
                f"Zone: All\n"
                f"Outgoing Operator: Raj Patel\n"
                f"Generated: {yesterday} 13:45\n"
                "─────────────────────────────\n\n"
                "🔑 KEY ISSUES\n"
                "- All critical items from night shift have been resolved\n"
                "- Forklift #2 had proximity sensor failure (near-miss) — now repaired and tested\n\n"
                "📊 SHIFT SUMMARY\n"
                "Productive morning shift with all major issues from overnight resolved. RM-104 bearing "
                "was replaced at 06:30 — vibration dropped from 3.2 to 1.8 mm/s. All 6 mills were at "
                "full speed by 07:15, bringing production rate to 38 bags/min.\n\n"
                "Safety incident at 09:00: Forklift #2 proximity sensor failed, causing a near-miss in "
                "the loading bay. The forklift was immediately taken offline, sensor replaced by 10:30, "
                "and verified with 10 test cycles. Incident report filed.\n\n"
                "Plansifter A had elevated particle bypass (8%) — screen replaced at noon, now at 0.3%. "
                "Shift closed at 91.3% efficiency and 98.2% quality — above targets.\n\n"
                "⚠️ PENDING ACTIONS\n"
                "1. Monitor Forklift #2 proximity sensor for next 24h (newly replaced)\n"
                "2. File safety incident follow-up report for near-miss event\n\n"
                "✅ RESOLVED DURING SHIFT\n"
                "- RM-104 bearing replaced — vibration normalised (1.8 mm/s)\n"
                "- Forklift #2 proximity sensor replaced and tested\n"
                "- Plansifter A screen replaced — quality back within spec\n"
                "- Production efficiency recovered to 91.3% (was 78% overnight)\n\n"
                "💡 RECOMMENDATIONS\n"
                "- Keep an eye on Forklift #2 — new sensor may need burn-in period\n"
                "- RM-104 should be monitored for 48h after bearing replacement\n"
                "- Good shift — maintain current pace for afternoon"
            ),
            "shift": "morning",
            "zone": "all",
            "operator": "Raj Patel",
            "generated_at": f"{yesterday}T13:45:00",
            "log_count": 6,
            "key_issues": [
                "All critical items from night shift resolved",
                "Forklift #2 proximity sensor failure (near-miss) — repaired",
            ],
        })

        # ── Yesterday Afternoon Shift (14:00 – 22:00) ──
        afternoon_key = f"{yesterday}|afternoon|all"
        self._logs[afternoon_key] = [
            ShiftLogEntry(
                id="seed-a1", timestamp=datetime.fromisoformat(f"{yesterday}T14:30:00"),
                operator="James Torres", zone="All", category="production",
                description="Shift started. All machines running normally. Forklift #2 proximity sensor confirmed stable.",
                severity="info", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-a2", timestamp=datetime.fromisoformat(f"{yesterday}T16:00:00"),
                operator="James Torres", zone="Milling", category="production",
                description="Roller Mill 2 (RM-102) showing slight efficiency drop — 94% vs 98% normal. Adjusted feed rate. Efficiency recovered to 97%.",
                severity="info", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-a3", timestamp=datetime.fromisoformat(f"{yesterday}T18:30:00"),
                operator="Anna Schmidt", zone="Packing", category="production",
                description="Packer Line 3 conveyor belt slippage detected. Tightened belt tension. No bags lost.",
                severity="warning", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-a4", timestamp=datetime.fromisoformat(f"{yesterday}T21:00:00"),
                operator="James Torres", zone="All", category="production",
                description="Afternoon shift total: 1,185 bags. Efficiency 89.7%. Quality 99.1%. Clean shift with no safety incidents.",
                severity="info", resolved=True,
            ),
        ]

        self._handover_history.insert(0, {
            "summary": (
                "─────────────────────────────\n"
                "📋 SHIFT HANDOVER BRIEFING\n"
                f"Shift: Afternoon shift (14:00 – 22:00)\n"
                f"Zone: All\n"
                f"Outgoing Operator: James Torres\n"
                f"Generated: {yesterday} 21:30\n"
                "─────────────────────────────\n\n"
                "🔑 KEY ISSUES\n"
                "- No critical issues — clean shift\n\n"
                "📊 SHIFT SUMMARY\n"
                "Smooth afternoon shift. All machines ran normally throughout. Forklift #2 (repaired "
                "this morning) operated without issues. RM-102 had a minor efficiency dip at 16:00 — "
                "feed rate was adjusted and efficiency recovered to 97%.\n\n"
                "Packer Line 3 had belt slippage at 18:30 — tension corrected immediately, no product "
                "loss. Overall a clean shift with no safety incidents. Production slightly below morning "
                "due to a 15-minute slowdown during the RM-102 adjustment.\n\n"
                "⚠️ PENDING ACTIONS\n"
                "1. Continue monitoring Forklift #2 proximity sensor (12h since replacement)\n"
                "2. Check Packer Line 3 belt tension at start of next shift\n\n"
                "✅ RESOLVED DURING SHIFT\n"
                "- RM-102 efficiency dip — feed rate adjusted\n"
                "- Packer Line 3 conveyor belt slippage — tension corrected\n\n"
                "💡 RECOMMENDATIONS\n"
                "- Packer Line 3 belt may need full replacement at next maintenance window\n"
                "- All systems stable for night shift"
            ),
            "shift": "afternoon",
            "zone": "all",
            "operator": "James Torres",
            "generated_at": f"{yesterday}T21:30:00",
            "log_count": 4,
            "key_issues": ["No critical issues — clean shift"],
        })

        # Also seed today's morning shift with a few early logs
        today = now.strftime("%Y-%m-%d")
        today_morning_key = f"{today}|morning|all"
        self._logs[today_morning_key] = [
            ShiftLogEntry(
                id="seed-tm1", timestamp=now.replace(hour=6, minute=15),
                operator="Raj Patel", zone="All", category="production",
                description="Morning shift started. Confirmed Packer Line 3 belt tension — holding firm. All machines online.",
                severity="info", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-tm2", timestamp=now.replace(hour=7, minute=45),
                operator="Raj Patel", zone="Milling", category="maintenance",
                description="RM-104 post-replacement check: vibration 1.7 mm/s, temperature 45°C — both within normal range. Bearing running smoothly.",
                severity="info", resolved=True,
            ),
            ShiftLogEntry(
                id="seed-tm3", timestamp=now.replace(hour=9, minute=30),
                operator="Lisa Wong", zone="Storage", category="production",
                description="Silo Beta fill level at 88%. Scheduled transfer to Silo Gamma to balance capacity.",
                severity="info", resolved=False,
            ),
        ]

        logger.info(f"Seeded {len(self._handover_history)} historical handovers and {sum(len(v) for v in self._logs.values())} shift log entries")

    def generate_handover(
        self,
        operator_name: str,
        shift: str,
        zone: str,
        extra_notes: str = "",
    ) -> Dict[str, Any]:
        """
        Generate an AI-summarised shift handover briefing.

        Returns dict with: summary, key_issues, log_count, generated_at
        """
        logs = self.get_logs(shift, zone)

        # Build the log text
        if logs:
            log_lines = []
            for entry in logs:
                ts = entry.timestamp.strftime("%H:%M")
                sev = entry.severity.upper()
                resolved = "✅" if entry.resolved else "🔴"
                log_lines.append(
                    f"[{ts}] [{sev}] [{entry.category}] {resolved} {entry.description}"
                    + (f" (Zone: {entry.zone})" if entry.zone else "")
                    + (f" — reported by {entry.operator}" if entry.operator else "")
                )
            log_text = "\n".join(log_lines)
        else:
            log_text = "No shift events were logged during this shift."

        shift_times = SHIFT_CONFIG["shifts"].get(shift, {})
        shift_label = f"{shift.capitalize()} shift ({shift_times.get('start', '?')} – {shift_times.get('end', '?')})"

        system_prompt = (
            "You are Industrial CLARA, the AI shift-handover assistant at an EV battery gigafactory.\n"
            "Generate a clear, structured shift handover briefing for the INCOMING crew.\n\n"
            "FORMAT your response exactly like this:\n"
            "─────────────────────────────\n"
            "📋 SHIFT HANDOVER BRIEFING\n"
            f"Shift: {shift_label}\n"
            f"Zone: {zone}\n"
            f"Outgoing Operator: {operator_name}\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            "─────────────────────────────\n\n"
            "🔑 KEY ISSUES (bullet list of unresolved/critical items)\n\n"
            "📊 SHIFT SUMMARY (2-3 paragraph overview)\n\n"
            "⚠️ PENDING ACTIONS (numbered list of things the incoming crew must address)\n\n"
            "✅ RESOLVED DURING SHIFT (brief list)\n\n"
            "💡 RECOMMENDATIONS (any suggestions for the next shift)\n\n"
            "RULES:\n"
            "- Be factual. Only reference events from the logs provided.\n"
            "- Highlight safety and quality issues first.\n"
            "- Keep it concise — the incoming crew reads this in 2 minutes.\n"
            "- If no logs exist, state that the shift was uneventful and recommend standard checks.\n"
        )

        user_content = f"SHIFT LOGS:\n{log_text}"
        if extra_notes:
            user_content += f"\n\nOPERATOR NOTES:\n{extra_notes}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        llm = self._get_llm()
        try:
            content = collapse_repetition(llm.invoke(messages).content or "")
        except Exception as e:  # transient Foundry Local blip -> degrade gracefully
            logger.warning(f"Handover LLM call failed ({type(e).__name__}: {e})")
            return {
                "summary": (
                    "⚠️ I couldn't reach the local AI service to generate the handover "
                    "briefing just now. Please try again in a moment."
                ),
                "key_issues": [],
                "log_count": len(logs),
                "shift": shift,
                "zone": zone,
                "operator": operator_name,
                "generated_at": datetime.now().isoformat(),
                "degraded": True,
            }

        # Extract key issues (lines starting with bullet/dash after KEY ISSUES)
        key_issues: List[str] = []
        in_key_section = False
        for line in content.split("\n"):
            stripped = line.strip()
            if "KEY ISSUES" in stripped.upper():
                in_key_section = True
                continue
            if in_key_section:
                if stripped.startswith(("- ", "• ", "* ")):
                    key_issues.append(stripped.lstrip("-•* ").strip())
                elif stripped and not stripped.startswith(("- ", "• ", "* ")):
                    in_key_section = False

        result = {
            "summary": content,
            "key_issues": key_issues,
            "log_count": len(logs),
            "shift": shift,
            "zone": zone,
            "operator": operator_name,
            "generated_at": datetime.now().isoformat(),
        }

        # Store in history
        self._handover_history.insert(0, result)

        return result
