"""Dump all nodes and relationships from the Kuzu OT Knowledge Graph."""
import sys
sys.path.insert(0, '.')
from knowledge_graph import OTKnowledgeGraph

kg = OTKnowledgeGraph()
kg.open()

print("=" * 70)
print("NODE TABLES")
print("=" * 70)

# Equipment nodes
result = kg.conn.execute("MATCH (e:Equipment) RETURN e.id, e.name, e.type, e.zone, e.criticality ORDER BY e.type, e.id")
print(f"\n--- Equipment ({result.get_num_tuples()} nodes) ---")
header = f"{'ID':<16} {'Name':<35} {'Type':<15} {'Zone':<16} {'Crit'}"
print(header)
print("-" * len(header))
while result.has_next():
    r = result.get_next()
    print(f"{r[0]:<16} {r[1]:<35} {r[2]:<15} {r[3]:<16} {r[4]}")

# Utility nodes
result = kg.conn.execute("MATCH (u:Utility) RETURN u.id, u.name, u.type ORDER BY u.id")
print(f"\n--- Utilities ({result.get_num_tuples()} nodes) ---")
header = f"{'ID':<20} {'Name':<38} {'Type'}"
print(header)
print("-" * len(header))
while result.has_next():
    r = result.get_next()
    print(f"{r[0]:<20} {r[1]:<38} {r[2]}")

# Safety systems
result = kg.conn.execute("MATCH (s:SafetySystem) RETURN s.id, s.name, s.type ORDER BY s.id")
print(f"\n--- Safety Systems ({result.get_num_tuples()} nodes) ---")
header = f"{'ID':<25} {'Name':<42} {'Type'}"
print(header)
print("-" * len(header))
while result.has_next():
    r = result.get_next()
    print(f"{r[0]:<25} {r[1]:<42} {r[2]}")

# Zones
result = kg.conn.execute("MATCH (z:Zone) RETURN z.id, z.name, z.sequence_order ORDER BY z.sequence_order")
print(f"\n--- Zones ({result.get_num_tuples()} nodes) ---")
while result.has_next():
    r = result.get_next()
    print(f"  {r[2]}. {r[0]:<18} {r[1]}")

print("\n")
print("=" * 70)
print("RELATIONSHIP TABLES")
print("=" * 70)

# Count all relationship types
rel_queries = [
    ("FEEDS_INTO", "MATCH ()-[r:FEEDS_INTO]->() RETURN count(r)"),
    ("POWERED_BY", "MATCH ()-[r:POWERED_BY]->() RETURN count(r)"),
    ("CONTROLLED_BY", "MATCH ()-[r:CONTROLLED_BY]->() RETURN count(r)"),
    ("SHARES_RESOURCE", "MATCH ()-[r:SHARES_RESOURCE]->() RETURN count(r)"),
    ("SAFETY_INTERLOCK", "MATCH ()-[r:SAFETY_INTERLOCK]->() RETURN count(r)"),
    ("LOCATED_IN", "MATCH ()-[r:LOCATED_IN]->() RETURN count(r)"),
    ("STARTUP_SEQUENCE", "MATCH ()-[r:STARTUP_SEQUENCE]->() RETURN count(r)"),
    ("SHUTDOWN_SEQUENCE", "MATCH ()-[r:SHUTDOWN_SEQUENCE]->() RETURN count(r)"),
    ("CAN_CAUSE_FAULT", "MATCH ()-[r:CAN_CAUSE_FAULT]->() RETURN count(r)"),
    ("UTILITY_FAULT", "MATCH ()-[r:UTILITY_FAULT]->() RETURN count(r)"),
]

print("\n--- Edge Counts ---")
total = 0
for name, query in rel_queries:
    result = kg.conn.execute(query)
    count = result.get_next()[0]
    total += count
    print(f"  {name:<20} {count:>4} edges")
print(f"  {'TOTAL':<20} {total:>4} edges")

# Show FEEDS_INTO details
print("\n--- FEEDS_INTO (material flow) ---")
result = kg.conn.execute("""
    MATCH (a:Equipment)-[r:FEEDS_INTO]->(b:Equipment)
    RETURN a.id, b.id, r.material, r.criticality
    ORDER BY a.id, b.id
""")
while result.has_next():
    r = result.get_next()
    print(f"  {r[0]:<16} --[{r[2]}]--> {r[1]:<16} ({r[3]})")

# Show STARTUP_SEQUENCE
print("\n--- STARTUP_SEQUENCE ---")
result = kg.conn.execute("""
    MATCH (a:Equipment)-[r:STARTUP_SEQUENCE]->(b:Equipment)
    RETURN r.sequence_group, r.step_order, a.name, b.name, r.delay_seconds
    ORDER BY r.sequence_group, r.step_order, b.name
""")
while result.has_next():
    r = result.get_next()
    print(f"  [{r[0]}] Step {r[1]}: {r[2]} -> {r[3]} (wait {r[4]}s)")

# Show SHUTDOWN_SEQUENCE
print("\n--- SHUTDOWN_SEQUENCE ---")
result = kg.conn.execute("""
    MATCH (a:Equipment)-[r:SHUTDOWN_SEQUENCE]->(b:Equipment)
    RETURN r.sequence_group, r.step_order, a.name, b.name, r.delay_seconds
    ORDER BY r.sequence_group, r.step_order, b.name
""")
while result.has_next():
    r = result.get_next()
    print(f"  [{r[0]}] Step {r[1]}: {r[2]} -> {r[3]} (wait {r[4]}s)")

# Show CAN_CAUSE_FAULT (equipment -> equipment)
print("\n--- CAN_CAUSE_FAULT (equipment faults) ---")
result = kg.conn.execute("""
    MATCH (a:Equipment)-[r:CAN_CAUSE_FAULT]->(b:Equipment)
    RETURN a.name, b.name, r.failure_mode, r.effect, r.probability, r.severity
    ORDER BY r.severity DESC, a.name
""")
while result.has_next():
    r = result.get_next()
    prob = int(r[4] * 100)
    print(f"  {r[0]:<30} --[{r[2]}]--> {r[1]:<30} effect={r[3]}, prob={prob}%, sev={r[5]}")

# Show UTILITY_FAULT (utility -> equipment)
print("\n--- UTILITY_FAULT (utility failures) ---")
result = kg.conn.execute("""
    MATCH (a:Utility)-[r:UTILITY_FAULT]->(b:Equipment)
    RETURN a.name, b.name, r.failure_mode, r.effect, r.probability, r.severity
    ORDER BY a.name, r.severity DESC
""")
while result.has_next():
    r = result.get_next()
    prob = int(r[4] * 100)
    print(f"  {r[0]:<30} --[{r[2]}]--> {r[1]:<30} effect={r[3]}, prob={prob}%, sev={r[5]}")

kg.close()
print("\n\nDone.")
