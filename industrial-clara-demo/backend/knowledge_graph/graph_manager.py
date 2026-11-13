"""
OT Knowledge Graph – Factory Equipment Dependency Model

Production-grade embedded graph database (Kuzu) for modeling OT-level
dependencies between machines, utilities, safety systems, and zones.

Supports Cypher queries for:
- Cascade impact analysis ("what breaks if I stop Roller Mill 3?")
- Upstream dependency tracing ("what must be running for Packer 1 to work?")
- Safety interlock chains ("what safety systems are tied to this machine?")
- Shared resource conflicts ("what else uses this compressed air line?")
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import kuzu

from config import BASE_DIR

logger = logging.getLogger(__name__)

DB_DIR = BASE_DIR / "knowledge_graph" / "ot_graph_db"


class OTKnowledgeGraph:
    """Manages the OT-level factory dependency graph using Kuzu."""

    def __init__(self, db_path: Path = DB_DIR):
        self.db_path = db_path
        self._db: Optional[kuzu.Database] = None
        self._conn: Optional[kuzu.Connection] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Open (or create) the graph database."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = kuzu.Database(str(self.db_path))
        self._conn = kuzu.Connection(self._db)
        logger.info("OT Knowledge Graph opened at %s", self.db_path)

    def close(self) -> None:
        if self._conn:
            self._conn = None
        if self._db:
            self._db = None

    @property
    def conn(self) -> kuzu.Connection:
        if self._conn is None:
            self.open()
        return self._conn  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Schema creation
    # ------------------------------------------------------------------

    def create_schema(self) -> None:
        """Create node and relationship tables if they don't exist."""
        c = self.conn

        # ── Node tables ──
        c.execute("""
            CREATE NODE TABLE IF NOT EXISTS Equipment(
                id STRING,
                name STRING,
                type STRING,
                zone STRING,
                criticality STRING,
                description STRING,
                PRIMARY KEY(id)
            )
        """)
        c.execute("""
            CREATE NODE TABLE IF NOT EXISTS Utility(
                id STRING,
                name STRING,
                type STRING,
                description STRING,
                PRIMARY KEY(id)
            )
        """)
        c.execute("""
            CREATE NODE TABLE IF NOT EXISTS SafetySystem(
                id STRING,
                name STRING,
                type STRING,
                description STRING,
                PRIMARY KEY(id)
            )
        """)
        c.execute("""
            CREATE NODE TABLE IF NOT EXISTS Zone(
                id STRING,
                name STRING,
                sequence_order INT64,
                description STRING,
                PRIMARY KEY(id)
            )
        """)

        # ── Relationship tables ──
        c.execute("""
            CREATE REL TABLE IF NOT EXISTS FEEDS_INTO(
                FROM Equipment TO Equipment,
                material STRING,
                criticality STRING,
                description STRING
            )
        """)
        c.execute("""
            CREATE REL TABLE IF NOT EXISTS POWERED_BY(
                FROM Equipment TO Utility,
                circuit STRING,
                criticality STRING,
                description STRING
            )
        """)
        c.execute("""
            CREATE REL TABLE IF NOT EXISTS CONTROLLED_BY(
                FROM Equipment TO Utility,
                protocol STRING,
                criticality STRING,
                description STRING
            )
        """)
        c.execute("""
            CREATE REL TABLE IF NOT EXISTS SHARES_RESOURCE(
                FROM Equipment TO Equipment,
                resource_type STRING,
                resource_id STRING,
                criticality STRING,
                description STRING
            )
        """)
        c.execute("""
            CREATE REL TABLE IF NOT EXISTS SAFETY_INTERLOCK(
                FROM Equipment TO SafetySystem,
                interlock_type STRING,
                criticality STRING,
                description STRING
            )
        """)
        c.execute("""
            CREATE REL TABLE IF NOT EXISTS LOCATED_IN(
                FROM Equipment TO Zone,
                position STRING
            )
        """)

        # ── Startup/Shutdown sequence tables ──
        c.execute("""
            CREATE REL TABLE IF NOT EXISTS STARTUP_SEQUENCE(
                FROM Equipment TO Equipment,
                sequence_group STRING,
                step_order INT64,
                delay_seconds INT64,
                reason STRING
            )
        """)
        c.execute("""
            CREATE REL TABLE IF NOT EXISTS SHUTDOWN_SEQUENCE(
                FROM Equipment TO Equipment,
                sequence_group STRING,
                step_order INT64,
                delay_seconds INT64,
                reason STRING
            )
        """)

        # ── Fault propagation table ──
        c.execute("""
            CREATE REL TABLE IF NOT EXISTS CAN_CAUSE_FAULT(
                FROM Equipment TO Equipment,
                failure_mode STRING,
                effect STRING,
                probability DOUBLE,
                propagation_delay_seconds INT64,
                severity STRING,
                description STRING
            )
        """)
        # Fault propagation from Utility → Equipment
        c.execute("""
            CREATE REL TABLE IF NOT EXISTS UTILITY_FAULT(
                FROM Utility TO Equipment,
                failure_mode STRING,
                effect STRING,
                probability DOUBLE,
                propagation_delay_seconds INT64,
                severity STRING,
                description STRING
            )
        """)

        logger.info("OT Knowledge Graph schema created")

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _insert_node(self, table: str, props: Dict[str, Any]) -> None:
        assignments = ", ".join(f"{k}: ${k}" for k in props.keys())
        try:
            self.conn.execute(
                f"CREATE (:{table} {{{assignments}}})",
                {k: v for k, v in props.items()},
            )
        except RuntimeError as e:
            if "primary key" in str(e).lower() or "already exists" in str(e).lower():
                pass  # Node already exists – idempotent
            else:
                raise

    def _insert_rel(self, rel_type: str, from_table: str, from_id: str,
                    to_table: str, to_id: str, props: Dict[str, Any] | None = None) -> None:
        prop_str = ""
        params: Dict[str, Any] = {"from_id": from_id, "to_id": to_id}
        if props:
            assignments = ", ".join(f"r.{k} = ${k}" for k in props.keys())
            prop_str = f"SET {assignments}"
            params.update(props)

        query = (
            f"MATCH (a:{from_table}), (b:{to_table}) "
            f"WHERE a.id = $from_id AND b.id = $to_id "
            f"CREATE (a)-[r:{rel_type}]->(b) {prop_str}"
        )
        try:
            self.conn.execute(query, params)
        except RuntimeError as e:
            if "already exists" in str(e).lower():
                pass
            else:
                raise

    def seed(self, data: Dict[str, Any]) -> None:
        """Populate the graph from a factory data dictionary.

        Expected keys:
            zones, equipment, utilities, safety_systems,
            feeds_into, powered_by, controlled_by, shares_resource, safety_interlock
        """
        for z in data.get("zones", []):
            self._insert_node("Zone", z)

        for e in data.get("equipment", []):
            self._insert_node("Equipment", e)

        for u in data.get("utilities", []):
            self._insert_node("Utility", u)

        for s in data.get("safety_systems", []):
            self._insert_node("SafetySystem", s)

        for r in data.get("feeds_into", []):
            self._insert_rel("FEEDS_INTO", "Equipment", r["from"], "Equipment", r["to"],
                             {k: v for k, v in r.items() if k not in ("from", "to")})

        for r in data.get("powered_by", []):
            self._insert_rel("POWERED_BY", "Equipment", r["from"], "Utility", r["to"],
                             {k: v for k, v in r.items() if k not in ("from", "to")})

        for r in data.get("controlled_by", []):
            self._insert_rel("CONTROLLED_BY", "Equipment", r["from"], "Utility", r["to"],
                             {k: v for k, v in r.items() if k not in ("from", "to")})

        for r in data.get("shares_resource", []):
            self._insert_rel("SHARES_RESOURCE", "Equipment", r["from"], "Equipment", r["to"],
                             {k: v for k, v in r.items() if k not in ("from", "to")})

        for r in data.get("safety_interlock", []):
            self._insert_rel("SAFETY_INTERLOCK", "Equipment", r["from"], "SafetySystem", r["to"],
                             {k: v for k, v in r.items() if k not in ("from", "to")})

        # Zone locations
        for r in data.get("located_in", []):
            self._insert_rel("LOCATED_IN", "Equipment", r["from"], "Zone", r["to"],
                             {k: v for k, v in r.items() if k not in ("from", "to")})

        # Startup sequences
        for r in data.get("startup_sequences", []):
            self._insert_rel("STARTUP_SEQUENCE", "Equipment", r["from"], "Equipment", r["to"],
                             {k: v for k, v in r.items() if k not in ("from", "to")})

        # Shutdown sequences
        for r in data.get("shutdown_sequences", []):
            self._insert_rel("SHUTDOWN_SEQUENCE", "Equipment", r["from"], "Equipment", r["to"],
                             {k: v for k, v in r.items() if k not in ("from", "to")})

        # Fault propagation (Equipment → Equipment and Utility → Equipment)
        for r in data.get("fault_propagation", []):
            from_id = r["from"]
            to_id = r["to"]
            props = {k: v for k, v in r.items() if k not in ("from", "to")}
            # Determine if source is utility or equipment
            if from_id.startswith("util-"):
                self._insert_rel("UTILITY_FAULT", "Utility", from_id, "Equipment", to_id, props)
            else:
                self._insert_rel("CAN_CAUSE_FAULT", "Equipment", from_id, "Equipment", to_id, props)

        logger.info("OT Knowledge Graph seeded")

    def reset_and_seed(self, data: Dict[str, Any]) -> None:
        """Drop and recreate the graph database, then seed with fresh data."""
        self.close()
        if self.db_path.exists():
            if self.db_path.is_dir():
                shutil.rmtree(self.db_path)
            else:
                self.db_path.unlink()
        self.open()
        self.create_schema()
        self.seed(data)

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def _query_to_dicts(self, cypher: str, params: Dict[str, Any] | None = None) -> List[Dict[str, Any]]:
        result = self.conn.execute(cypher, params or {})
        rows = []
        while result.has_next():
            row = result.get_next()
            col_names = result.get_column_names()
            rows.append(dict(zip(col_names, row)))
        return rows

    # ------------------------------------------------------------------
    # Dependency analysis queries
    # ------------------------------------------------------------------

    def get_downstream_cascade(self, equipment_id: str, max_depth: int = 10) -> List[Dict[str, Any]]:
        """What equipment is affected if this machine stops?

        Traverses FEEDS_INTO edges downstream to find everything that
        depends on this machine's output.
        """
        rows = self._query_to_dicts(
            """
            MATCH (source:Equipment {id: $id})-[r:FEEDS_INTO*1..%d]->(downstream:Equipment)
            RETURN downstream.id AS id,
                   downstream.name AS name,
                   downstream.type AS type,
                   downstream.criticality AS criticality
            """ % max_depth,
            {"id": equipment_id},
        )
        return rows

    def get_upstream_dependencies(self, equipment_id: str, max_depth: int = 10) -> List[Dict[str, Any]]:
        """What must be running for this machine to operate?

        Traverses FEEDS_INTO edges upstream.
        """
        rows = self._query_to_dicts(
            """
            MATCH (upstream:Equipment)-[r:FEEDS_INTO*1..%d]->(target:Equipment {id: $id})
            RETURN upstream.id AS id,
                   upstream.name AS name,
                   upstream.type AS type,
                   upstream.criticality AS criticality
            """ % max_depth,
            {"id": equipment_id},
        )
        return rows

    def get_safety_interlocks(self, equipment_id: str) -> List[Dict[str, Any]]:
        """What safety systems are tied to this machine?"""
        return self._query_to_dicts(
            """
            MATCH (e:Equipment {id: $id})-[r:SAFETY_INTERLOCK]->(s:SafetySystem)
            RETURN s.id AS id,
                   s.name AS name,
                   s.type AS type,
                   r.interlock_type AS interlock_type,
                   r.criticality AS criticality,
                   r.description AS description
            """,
            {"id": equipment_id},
        )

    def get_shared_resources(self, equipment_id: str) -> List[Dict[str, Any]]:
        """What other equipment shares resources with this machine?"""
        return self._query_to_dicts(
            """
            MATCH (e:Equipment {id: $id})-[r:SHARES_RESOURCE]-(other:Equipment)
            WHERE other.id <> $id
            RETURN other.id AS id,
                   other.name AS name,
                   other.type AS type,
                   r.resource_type AS resource_type,
                   r.resource_id AS resource_id,
                   r.description AS description
            """,
            {"id": equipment_id},
        )

    def get_utility_dependencies(self, equipment_id: str) -> List[Dict[str, Any]]:
        """What utilities (power, air, control) does this machine need?"""
        powered = self._query_to_dicts(
            """
            MATCH (e:Equipment {id: $id})-[r:POWERED_BY]->(u:Utility)
            RETURN u.id AS id,
                   u.name AS name,
                   u.type AS type,
                   'POWERED_BY' AS relationship,
                   r.criticality AS criticality,
                   r.description AS description
            """,
            {"id": equipment_id},
        )
        controlled = self._query_to_dicts(
            """
            MATCH (e:Equipment {id: $id})-[r:CONTROLLED_BY]->(u:Utility)
            RETURN u.id AS id,
                   u.name AS name,
                   u.type AS type,
                   'CONTROLLED_BY' AS relationship,
                   r.criticality AS criticality,
                   r.description AS description
            """,
            {"id": equipment_id},
        )
        return powered + controlled

    def get_full_impact_analysis(self, equipment_id: str) -> Dict[str, Any]:
        """Complete impact report: downstream cascade + safety + shared resources + utilities.

        This is the primary tool the agent calls before recommending any machine action.
        """
        # Get the equipment info first
        info = self._query_to_dicts(
            "MATCH (e:Equipment {id: $id}) RETURN e.id AS id, e.name AS name, "
            "e.type AS type, e.zone AS zone, e.criticality AS criticality, "
            "e.description AS description",
            {"id": equipment_id},
        )
        if not info:
            return {"error": f"Equipment '{equipment_id}' not found in knowledge graph"}

        equipment = info[0]
        downstream = self.get_downstream_cascade(equipment_id)
        upstream = self.get_upstream_dependencies(equipment_id)
        interlocks = self.get_safety_interlocks(equipment_id)
        shared = self.get_shared_resources(equipment_id)
        utilities = self.get_utility_dependencies(equipment_id)

        # Build human-readable summary
        summary_parts = [f"Impact analysis for {equipment['name']} ({equipment_id}):"]

        if downstream:
            names = [f"{d['name']}" for d in downstream]
            summary_parts.append(
                f"⚠️ DOWNSTREAM CASCADE: Stopping this will affect {len(downstream)} machine(s): {', '.join(names)}"
            )
        else:
            summary_parts.append("✅ No downstream production dependencies.")

        if upstream:
            names = [f"{u['name']}" for u in upstream]
            summary_parts.append(
                f"🔗 UPSTREAM DEPENDENCIES: Requires {len(upstream)} machine(s) running: {', '.join(names)}"
            )

        if interlocks:
            names = [f"{il['name']} ({il['interlock_type']})" for il in interlocks]
            summary_parts.append(
                f"🔒 SAFETY INTERLOCKS: {len(interlocks)} interlock(s): {', '.join(names)}"
            )

        if shared:
            resources = [f"{s['name']} (shares {s['resource_type']})" for s in shared]
            summary_parts.append(
                f"🔄 SHARED RESOURCES: {len(shared)} co-dependent machine(s): {', '.join(resources)}"
            )

        if utilities:
            utils = [f"{u['name']} ({u['relationship']})" for u in utilities]
            summary_parts.append(
                f"⚡ UTILITIES: {', '.join(utils)}"
            )

        return {
            "equipment": equipment,
            "downstream_cascade": downstream,
            "upstream_dependencies": upstream,
            "safety_interlocks": interlocks,
            "shared_resources": shared,
            "utility_dependencies": utilities,
            "summary": "\n".join(summary_parts),
            "total_affected": len(downstream) + len(shared),
            "has_safety_interlocks": len(interlocks) > 0,
        }

    def get_equipment_context(self, equipment_id: str) -> str:
        """Short dependency context string suitable for prompt injection."""
        report = self.get_full_impact_analysis(equipment_id)
        if "error" in report:
            return ""
        return report["summary"]

    def get_utility_impact_analysis(self, utility_id: str) -> Dict[str, Any]:
        """Impact analysis for a utility going down — what equipment depends on it."""
        # Get the utility info
        info = self._query_to_dicts(
            "MATCH (u:Utility {id: $id}) RETURN u.id AS id, u.name AS name, "
            "u.type AS type, u.description AS description",
            {"id": utility_id},
        )
        if not info:
            return {"error": f"Utility '{utility_id}' not found in knowledge graph"}

        utility = info[0]

        # Equipment powered by this utility
        powered = self._query_to_dicts(
            "MATCH (e:Equipment)-[:POWERED_BY]->(u:Utility {id: $id}) "
            "RETURN e.id AS id, e.name AS name, e.type AS type",
            {"id": utility_id},
        )

        # Equipment controlled by this utility
        controlled = self._query_to_dicts(
            "MATCH (e:Equipment)-[:CONTROLLED_BY]->(u:Utility {id: $id}) "
            "RETURN e.id AS id, e.name AS name, e.type AS type",
            {"id": utility_id},
        )

        # Fault propagation from this utility
        faults = self._query_to_dicts(
            "MATCH (u:Utility {id: $id})-[r:UTILITY_FAULT]->(e:Equipment) "
            "RETURN e.id AS id, e.name AS name, r.failure_mode AS failure_mode, "
            "r.effect AS effect, r.probability AS probability, "
            "r.propagation_delay_seconds AS delay, r.severity AS severity, "
            "r.description AS description",
            {"id": utility_id},
        )

        # Build summary
        summary_parts = [f"Impact analysis for utility **{utility['name']}** ({utility_id}):"]
        summary_parts.append(f"📋 Type: {utility['type']} | {utility.get('description', '')}")

        if powered:
            names = [e['name'] for e in powered]
            summary_parts.append(
                f"⚡ POWERS {len(powered)} machine(s): {', '.join(names)}"
            )
            summary_parts.append("   → All these machines will STOP if this utility fails")

        if controlled:
            names = [e['name'] for e in controlled]
            summary_parts.append(
                f"🎛️ CONTROLS {len(controlled)} machine(s): {', '.join(names)}"
            )
            summary_parts.append("   → These machines lose supervisory control")

        if faults:
            summary_parts.append(f"\n⚠️ FAULT PROPAGATION ({len(faults)} affected):")
            for f in sorted(faults, key=lambda x: x.get('probability', 0), reverse=True):
                prob = f.get('probability', 0)
                sev = f.get('severity', 'unknown')
                delay = f.get('delay', 0)
                icon = "🔴" if sev == "critical" else "🟠" if sev == "high" else "🟡"
                summary_parts.append(
                    f"   {icon} **{f['name']}** — {f['failure_mode']} → {f['effect']} "
                    f"(prob: {prob*100:.0f}%, delay: {delay}s, severity: {sev})"
                )
                if f.get('description'):
                    summary_parts.append(f"      📋 {f['description']}")

        total_affected = len(set(e['id'] for e in powered + controlled))
        summary_parts.append(f"\n🏭 **Total equipment at risk: {total_affected}**")

        return {
            "utility": utility,
            "powered_equipment": powered,
            "controlled_equipment": controlled,
            "fault_propagation": faults,
            "summary": "\n".join(summary_parts),
            "total_affected": total_affected,
        }

    def get_all_equipment(self) -> List[Dict[str, Any]]:
        """List all equipment in the graph."""
        return self._query_to_dicts(
            "MATCH (e:Equipment) RETURN e.id AS id, e.name AS name, "
            "e.type AS type, e.zone AS zone, e.criticality AS criticality"
        )

    # ------------------------------------------------------------------
    # Startup/Shutdown Sequence queries
    # ------------------------------------------------------------------

    def get_startup_sequence(self, sequence_group: str = "milling_line") -> List[Dict[str, Any]]:
        """Get the ordered startup sequence for a named group.

        Returns steps sorted by step_order, with equipment names and timing.
        """
        rows = self._query_to_dicts(
            """
            MATCH (a:Equipment)-[r:STARTUP_SEQUENCE]->(b:Equipment)
            WHERE r.sequence_group = $grp
            RETURN r.step_order AS step_order,
                   a.id AS prerequisite_id,
                   a.name AS prerequisite_name,
                   b.id AS target_id,
                   b.name AS target_name,
                   r.delay_seconds AS delay_seconds,
                   r.reason AS reason
            ORDER BY r.step_order
            """,
            {"grp": sequence_group},
        )
        return rows

    def get_shutdown_sequence(self, sequence_group: str = "milling_line") -> List[Dict[str, Any]]:
        """Get the ordered shutdown sequence for a named group.

        Returns steps sorted by step_order, with equipment names and timing.
        """
        rows = self._query_to_dicts(
            """
            MATCH (a:Equipment)-[r:SHUTDOWN_SEQUENCE]->(b:Equipment)
            WHERE r.sequence_group = $grp
            RETURN r.step_order AS step_order,
                   a.id AS stop_first_id,
                   a.name AS stop_first_name,
                   b.id AS stop_after_id,
                   b.name AS stop_after_name,
                   r.delay_seconds AS delay_seconds,
                   r.reason AS reason
            ORDER BY r.step_order
            """,
            {"grp": sequence_group},
        )
        return rows

    def format_startup_sequence(self, sequence_group: str = "milling_line") -> str:
        """Human-readable startup procedure."""
        steps = self.get_startup_sequence(sequence_group)
        if not steps:
            return f"No startup sequence found for '{sequence_group}'."

        # Group by step_order
        from collections import defaultdict
        grouped: Dict[int, List[Dict]] = defaultdict(list)
        for s in steps:
            grouped[s["step_order"]].append(s)

        lines = [f"## ⚡ Startup Sequence: {sequence_group.replace('_', ' ').title()}", ""]
        total_time = 0
        for order in sorted(grouped.keys()):
            step_items = grouped[order]
            delay = step_items[0]["delay_seconds"]
            targets = [s["target_name"] for s in step_items]
            reason = step_items[0]["reason"]

            lines.append(f"**Step {order}** — Start: {', '.join(targets)}")
            lines.append(f"   ⏱️ Wait {delay}s after completion | 📋 {reason}")
            lines.append("")
            total_time += delay

        lines.append(f"---\n**Total estimated startup time:** ~{total_time}s ({total_time // 60}m {total_time % 60}s)")
        return "\n".join(lines)

    def format_shutdown_sequence(self, sequence_group: str = "milling_line") -> str:
        """Human-readable shutdown procedure."""
        steps = self.get_shutdown_sequence(sequence_group)
        if not steps:
            return f"No shutdown sequence found for '{sequence_group}'."

        from collections import defaultdict
        grouped: Dict[int, List[Dict]] = defaultdict(list)
        for s in steps:
            grouped[s["step_order"]].append(s)

        lines = [f"## 🛑 Shutdown Sequence: {sequence_group.replace('_', ' ').title()}", ""]
        total_time = 0
        for order in sorted(grouped.keys()):
            step_items = grouped[order]
            delay = step_items[0]["delay_seconds"]
            stop_names = [s["stop_first_name"] for s in step_items]
            reason = step_items[0]["reason"]

            lines.append(f"**Step {order}** — Stop: {', '.join(stop_names)}")
            lines.append(f"   ⏱️ Wait {delay}s before next step | 📋 {reason}")
            lines.append("")
            total_time += delay

        lines.append(f"---\n**Total estimated shutdown time:** ~{total_time}s ({total_time // 60}m {total_time % 60}s)")
        lines.append("\n⚠️ **CRITICAL:** Dust collector must remain running for 2 minutes after all other equipment stops.")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Fault Propagation / Root Cause Analysis queries
    # ------------------------------------------------------------------

    def get_fault_propagation_from(self, equipment_id: str) -> List[Dict[str, Any]]:
        """What faults can this equipment's failure cause downstream?"""
        equip_faults = self._query_to_dicts(
            """
            MATCH (source:Equipment {id: $id})-[r:CAN_CAUSE_FAULT]->(target:Equipment)
            RETURN target.id AS affected_id,
                   target.name AS affected_name,
                   r.failure_mode AS failure_mode,
                   r.effect AS effect,
                   r.probability AS probability,
                   r.propagation_delay_seconds AS delay_seconds,
                   r.severity AS severity,
                   r.description AS description
            ORDER BY r.propagation_delay_seconds
            """,
            {"id": equipment_id},
        )
        return equip_faults

    def get_fault_propagation_to(self, equipment_id: str) -> List[Dict[str, Any]]:
        """What could cause a fault on this equipment? (Root cause candidates)"""
        # From other equipment
        from_equip = self._query_to_dicts(
            """
            MATCH (source:Equipment)-[r:CAN_CAUSE_FAULT]->(target:Equipment {id: $id})
            RETURN source.id AS source_id,
                   source.name AS source_name,
                   'equipment' AS source_type,
                   r.failure_mode AS failure_mode,
                   r.effect AS effect,
                   r.probability AS probability,
                   r.propagation_delay_seconds AS delay_seconds,
                   r.severity AS severity,
                   r.description AS description
            ORDER BY r.probability DESC
            """,
            {"id": equipment_id},
        )
        # From utilities
        from_util = self._query_to_dicts(
            """
            MATCH (source:Utility)-[r:UTILITY_FAULT]->(target:Equipment {id: $id})
            RETURN source.id AS source_id,
                   source.name AS source_name,
                   'utility' AS source_type,
                   r.failure_mode AS failure_mode,
                   r.effect AS effect,
                   r.probability AS probability,
                   r.propagation_delay_seconds AS delay_seconds,
                   r.severity AS severity,
                   r.description AS description
            ORDER BY r.probability DESC
            """,
            {"id": equipment_id},
        )
        return from_equip + from_util

    def trace_root_cause(self, equipment_id: str, symptom: str = None) -> Dict[str, Any]:
        """Full root cause analysis for an alarming machine.

        Traces backwards through fault propagation edges to find what
        could have caused the current fault on this equipment.
        Optionally filters by symptom (e.g. 'high_vibration', 'overheat').
        """
        causes = self.get_fault_propagation_to(equipment_id)
        downstream = self.get_fault_propagation_from(equipment_id)

        # Filter by symptom/effect if provided
        if symptom:
            symptom_lower = symptom.lower()
            causes = [c for c in causes if symptom_lower in c.get("effect", "").lower()
                      or symptom_lower in c.get("failure_mode", "").lower()]

        # Get equipment info
        info = self._query_to_dicts(
            "MATCH (e:Equipment {id: $id}) RETURN e.name AS name, e.type AS type",
            {"id": equipment_id},
        )
        name = info[0]["name"] if info else equipment_id

        # Build human-readable report
        lines = [f"## 🔍 Root Cause Analysis: {name}", ""]

        if causes:
            lines.append("### Possible Root Causes (what could be causing this fault):")
            lines.append("")
            for i, c in enumerate(causes, 1):
                prob_pct = int(c["probability"] * 100)
                delay = c["delay_seconds"]
                sev_icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "⚪"}.get(c["severity"], "❓")
                lines.append(f"{i}. {sev_icon} **{c['source_name']}** — {c['failure_mode'].replace('_', ' ')}")
                lines.append(f"   → Effect: {c['effect'].replace('_', ' ')} | Probability: {prob_pct}% | Propagation: {delay}s")
                lines.append(f"   📋 {c['description']}")
                lines.append("")
        else:
            lines.append("✅ No known upstream fault sources in the knowledge graph.")
            lines.append("")

        if downstream:
            lines.append("### ⚠️ If this fault persists, it may cascade to:")
            lines.append("")
            for d in downstream:
                delay = d["delay_seconds"]
                lines.append(f"- **{d['affected_name']}** — {d['effect'].replace('_', ' ')} (within {delay}s)")
            lines.append("")

        return {
            "equipment_id": equipment_id,
            "equipment_name": name,
            "root_causes": causes,
            "downstream_effects": downstream,
            "summary": "\n".join(lines),
        }

    def format_fault_propagation(self, equipment_id: str) -> str:
        """Human-readable fault propagation report for display."""
        result = self.trace_root_cause(equipment_id)
        return result["summary"]
