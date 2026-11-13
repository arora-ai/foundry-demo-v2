"""Quick test: seed the OT knowledge graph and run dependency queries."""
from knowledge_graph.graph_manager import OTKnowledgeGraph
from knowledge_graph.factory_data import FACTORY_DATA

kg = OTKnowledgeGraph()
kg.reset_and_seed(FACTORY_DATA)

# Test 1: Cascade impact of stopping the central conveyor
print("=== CASCADE IMPACT: Central Conveyor ===")
report = kg.get_full_impact_analysis("conv-main")
print(report["summary"])
print()

# Test 2: What must be running for Packer 1?
print("=== FULL IMPACT: Pack Line 1 ===")
report2 = kg.get_full_impact_analysis("packer-0")
print(report2["summary"])
print()

# Test 3: Roller Mill 3 safety interlocks
print("=== SAFETY INTERLOCKS: RM-103 ===")
interlocks = kg.get_safety_interlocks("rm-103")
for il in interlocks:
    print(f"  {il['name']} ({il['interlock_type']}): {il['description']}")
print()

# Test 4: Shared resources for RM-101
print("=== SHARED RESOURCES: RM-101 ===")
shared = kg.get_shared_resources("rm-101")
for s in shared:
    print(f"  {s['name']} shares {s['resource_type']}: {s['description']}")
print()

# Test 5: Node count
equip = kg.get_all_equipment()
print(f"Total: {len(equip)} equipment nodes in graph")
kg.close()
print("DONE")
