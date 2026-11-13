"""Export OT Knowledge Graph as Neo4j-compatible Cypher CREATE statements.
Paste the output into Neo4j Browser (or Aura) to visualize the graph."""
import sys
sys.path.insert(0, '.')
from knowledge_graph.factory_data import FACTORY_DATA

lines = []
lines.append("// ============================================================")
lines.append("// OT Knowledge Graph – Neo4j Import Script")
lines.append("// Grain Mill Digital Twin – Full Dependency Model")
lines.append("// ============================================================")
lines.append("")
lines.append("// Clear existing data (optional)")
lines.append("// MATCH (n) DETACH DELETE n;")
lines.append("")

# --- Nodes ---
lines.append("// === ZONES ===")
for z in FACTORY_DATA["zones"]:
    props = f'id: "{z["id"]}", name: "{z["name"]}", sequence_order: {z["sequence_order"]}, description: "{z["description"]}"'
    lines.append(f'CREATE (:{z["id"].replace("-","_")}:Zone {{{props}}})')

lines.append("")
lines.append("// === EQUIPMENT ===")
for e in FACTORY_DATA["equipment"]:
    desc = e["description"].replace('"', '\\"')
    props = f'id: "{e["id"]}", name: "{e["name"]}", type: "{e["type"]}", zone: "{e["zone"]}", criticality: "{e["criticality"]}", description: "{desc}"'
    var = e["id"].replace("-", "_")
    lines.append(f'CREATE ({var}:Equipment {{{props}}})')

lines.append("")
lines.append("// === UTILITIES ===")
for u in FACTORY_DATA["utilities"]:
    desc = u["description"].replace('"', '\\"')
    props = f'id: "{u["id"]}", name: "{u["name"]}", type: "{u["type"]}", description: "{desc}"'
    var = u["id"].replace("-", "_")
    lines.append(f'CREATE ({var}:Utility {{{props}}})')

lines.append("")
lines.append("// === SAFETY SYSTEMS ===")
for s in FACTORY_DATA["safety_systems"]:
    desc = s["description"].replace('"', '\\"')
    props = f'id: "{s["id"]}", name: "{s["name"]}", type: "{s["type"]}", description: "{desc}"'
    var = s["id"].replace("-", "_")
    lines.append(f'CREATE ({var}:SafetySystem {{{props}}})')

# --- Relationships ---
def var(id_str):
    return id_str.replace("-", "_")

lines.append("")
lines.append(";")
lines.append("")
lines.append("// === FEEDS_INTO (Material Flow) ===")
for r in FACTORY_DATA["feeds_into"]:
    desc = r.get("description", "").replace('"', '\\"')
    lines.append(
        f'MATCH (a:Equipment {{id: "{r["from"]}"}}), (b:Equipment {{id: "{r["to"]}"}}) '
        f'CREATE (a)-[:FEEDS_INTO {{material: "{r["material"]}", criticality: "{r["criticality"]}", description: "{desc}"}}]->(b)'
    )

lines.append("")
lines.append("// === POWERED_BY ===")
for r in FACTORY_DATA["powered_by"]:
    desc = r.get("description", "").replace('"', '\\"')
    lines.append(
        f'MATCH (a:Equipment {{id: "{r["from"]}"}}), (b:Utility {{id: "{r["to"]}"}}) '
        f'CREATE (a)-[:POWERED_BY {{circuit: "{r.get("circuit","")}", criticality: "{r["criticality"]}", description: "{desc}"}}]->(b)'
    )

lines.append("")
lines.append("// === CONTROLLED_BY ===")
for r in FACTORY_DATA["controlled_by"]:
    desc = r.get("description", "").replace('"', '\\"')
    lines.append(
        f'MATCH (a:Equipment {{id: "{r["from"]}"}}), (b:Utility {{id: "{r["to"]}"}}) '
        f'CREATE (a)-[:CONTROLLED_BY {{protocol: "{r.get("protocol","")}", criticality: "{r["criticality"]}", description: "{desc}"}}]->(b)'
    )

lines.append("")
lines.append("// === SHARES_RESOURCE ===")
for r in FACTORY_DATA["shares_resource"]:
    desc = r.get("description", "").replace('"', '\\"')
    lines.append(
        f'MATCH (a:Equipment {{id: "{r["from"]}"}}), (b:Equipment {{id: "{r["to"]}"}}) '
        f'CREATE (a)-[:SHARES_RESOURCE {{resource_type: "{r["resource_type"]}", resource_id: "{r["resource_id"]}", criticality: "{r["criticality"]}", description: "{desc}"}}]->(b)'
    )

lines.append("")
lines.append("// === SAFETY_INTERLOCK ===")
for r in FACTORY_DATA["safety_interlock"]:
    desc = r.get("description", "").replace('"', '\\"')
    lines.append(
        f'MATCH (a:Equipment {{id: "{r["from"]}"}}), (b:SafetySystem {{id: "{r["to"]}"}}) '
        f'CREATE (a)-[:SAFETY_INTERLOCK {{interlock_type: "{r["interlock_type"]}", criticality: "{r["criticality"]}", description: "{desc}"}}]->(b)'
    )

lines.append("")
lines.append("// === LOCATED_IN ===")
for r in FACTORY_DATA["located_in"]:
    lines.append(
        f'MATCH (a:Equipment {{id: "{r["from"]}"}}), (b:Zone {{id: "{r["to"]}"}}) '
        f'CREATE (a)-[:LOCATED_IN {{position: "{r.get("position","")}"}}]->(b)'
    )

lines.append("")
lines.append("// === STARTUP_SEQUENCE ===")
for r in FACTORY_DATA["startup_sequences"]:
    reason = r["reason"].replace('"', '\\"')
    lines.append(
        f'MATCH (a:Equipment {{id: "{r["from"]}"}}), (b:Equipment {{id: "{r["to"]}"}}) '
        f'CREATE (a)-[:STARTUP_SEQUENCE {{sequence_group: "{r["sequence_group"]}", step_order: {r["step_order"]}, delay_seconds: {r["delay_seconds"]}, reason: "{reason}"}}]->(b)'
    )

lines.append("")
lines.append("// === SHUTDOWN_SEQUENCE ===")
for r in FACTORY_DATA["shutdown_sequences"]:
    reason = r["reason"].replace('"', '\\"')
    lines.append(
        f'MATCH (a:Equipment {{id: "{r["from"]}"}}), (b:Equipment {{id: "{r["to"]}"}}) '
        f'CREATE (a)-[:SHUTDOWN_SEQUENCE {{sequence_group: "{r["sequence_group"]}", step_order: {r["step_order"]}, delay_seconds: {r["delay_seconds"]}, reason: "{reason}"}}]->(b)'
    )

lines.append("")
lines.append("// === CAN_CAUSE_FAULT / UTILITY_FAULT ===")
for r in FACTORY_DATA["fault_propagation"]:
    desc = r["description"].replace('"', '\\"')
    from_id = r["from"]
    to_id = r["to"]
    props = (
        f'failure_mode: "{r["failure_mode"]}", effect: "{r["effect"]}", '
        f'probability: {r["probability"]}, propagation_delay_seconds: {r["propagation_delay_seconds"]}, '
        f'severity: "{r["severity"]}", description: "{desc}"'
    )
    if from_id.startswith("util-"):
        rel_type = "UTILITY_FAULT"
        from_label = "Utility"
    else:
        rel_type = "CAN_CAUSE_FAULT"
        from_label = "Equipment"
    lines.append(
        f'MATCH (a:{from_label} {{id: "{from_id}"}}), (b:Equipment {{id: "{to_id}"}}) '
        f'CREATE (a)-[:{rel_type} {{{props}}}]->(b)'
    )

lines.append("")
lines.append("// === Done! Run MATCH (n) RETURN n to visualize ===")

output = "\n".join(lines)

# Write to file
output_path = "neo4j_export.cypher"
with open(output_path, "w", encoding="utf-8") as f:
    f.write(output)

print(f"Exported {len(lines)} Cypher statements to: {output_path}")
print(f"Nodes: {len(FACTORY_DATA['zones']) + len(FACTORY_DATA['equipment']) + len(FACTORY_DATA['utilities']) + len(FACTORY_DATA['safety_systems'])}")
edge_count = sum(len(FACTORY_DATA[k]) for k in [
    "feeds_into", "powered_by", "controlled_by", "shares_resource",
    "safety_interlock", "located_in", "startup_sequences", "shutdown_sequences", "fault_propagation"
])
print(f"Edges: {edge_count}")
print(f"\nTo use: paste contents into Neo4j Browser query box (or use :source command)")
