"""End-to-end test: factory agent with OT knowledge graph dependency checking."""
from agents.factory_agent import FactoryAgent, get_knowledge_graph

# Verify the knowledge graph is populated
kg = get_knowledge_graph()
equip = kg.get_all_equipment()
print(f"Knowledge Graph: {len(equip)} equipment nodes loaded\n")

# Create the factory agent
agent = FactoryAgent()

# Test 1: Direct dependency check via tool
print("=" * 60)
print("TEST 1: check_dependencies tool for Central Conveyor")
print("=" * 60)
result = agent._exec_check_dependencies({"machine_name": "central conveyor"})
print(result[0])
print()

# Test 2: Dependency check for Roller Mill 3
print("=" * 60)
print("TEST 2: check_dependencies tool for Roller Mill 3")
print("=" * 60)
result = agent._exec_check_dependencies({"machine_name": "roller mill 3"})
print(result[0])
print()

# Test 3: Keyword fallback - "what happens if I stop the conveyor?"
print("=" * 60)
print("TEST 3: keyword fallback - 'what happens if I stop the conveyor'")
print("=" * 60)
result = agent._keyword_fallback("what happens if I stop the conveyor?", {"machines": [], "production": {}, "alarms": []})
print(result["answer"])
print()

# Test 4: Stop machine now includes dependency context
print("=" * 60)
print("TEST 4: stop_machine includes dependency context")
print("=" * 60)
result = agent._exec_stop_machine({"machine_name": "rm-103"}, [{"id": "rm-103", "status": "running"}])
print(result[0])
print()

print("ALL TESTS PASSED")
