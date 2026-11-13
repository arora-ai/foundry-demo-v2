"""Quick test of handover seed data."""
from agents.handover_agent import ShiftHandoverAgent

agent = ShiftHandoverAgent()
print(f"History count: {len(agent._handover_history)}")
print(f"Log buckets: {list(agent._logs.keys())}")
for h in agent._handover_history:
    ts = h["generated_at"][:16]
    op = h["operator"]
    sh = h["shift"]
    issues = len(h["key_issues"])
    logs = h["log_count"]
    print(f"  [{ts}] {sh} shift by {op} -- {issues} issues, {logs} logs")

print("\n--- Latest handover ---")
history = agent.get_handover_history(limit=3)
latest = history[0]
print(f"Shift: {latest['shift']}, Operator: {latest['operator']}")
print(latest["summary"][:500])
print("...")
