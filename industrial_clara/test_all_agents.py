"""Cross-agent test: verifies routing + tool-calling across all CLARA agents."""
import urllib.request, json, time

API = "http://127.0.0.1:8000/api/chat"

STATE = {
    "machines": [
        {"id": "rm-103", "name": "Roller Mill 3", "type": "ROLLER_MILL", "status": "idle",
         "metrics": {"rpm": 0, "temperature": 25.0, "vibration": 0.1, "load": 0, "wear": 15, "efficiency": 100}},
        {"id": "silo-0", "name": "Silo Alpha", "type": "SILO", "status": "running",
         "metrics": {"rpm": 0, "temperature": 22.0, "vibration": 0.5, "load": 60, "wear": 5, "efficiency": 100},
         "fillLevel": 78.5},
        {"id": "rm-104", "name": "Roller Mill 4", "type": "ROLLER_MILL", "status": "running",
         "metrics": {"rpm": 1200, "temperature": 62.0, "vibration": 2.8, "load": 75, "wear": 72, "efficiency": 78}},
    ],
    "production": {
        "productionSpeed": 0.8,
        "totalBagsProduced": 1234,
        "metrics": {"throughput": 28.5, "efficiency": 85.2, "uptime": 92.0, "quality": 97.5},
    },
    "alarms": [
        {"id": "alm-1", "tagId": "RM104.TT001", "type": "HI", "priority": "HIGH",
         "currentValue": 62.0, "threshold": 65.0, "acknowledged": False},
    ],
}

def call(label, msg, factory_state=None, expect_agent=None):
    payload = {"message": msg, "session_id": "cross-test"}
    if factory_state:
        payload["factory_state"] = factory_state
    body = json.dumps(payload).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    resp = urllib.request.urlopen(req, timeout=600)
    elapsed = time.time() - t0
    data = json.loads(resp.read())
    agent = data.get("agent", "?")
    actions = data.get("actions", [])
    ok = "PASS" if (not expect_agent or expect_agent.lower() in agent.lower()) else "FAIL"

    print(f"\n{'='*70}")
    print(f"[{ok}] {label}  ({elapsed:.1f}s)")
    print(f"  Agent:   {agent}")
    print(f"  Actions: {len(actions)} {[a.get('type') for a in actions]}")
    print(f"  Answer:  {data['response'][:200]}...")
    return ok == "PASS"

results = []

# ── Factory Agent (tool-calling) ──
print("\n" + "="*70)
print("FACTORY AGENT (tool-calling)")
print("="*70)
results.append(call("Factory: status overview", "Show me the factory status", STATE, "Factory"))
results.append(call("Factory: start machine", "Start Roller Mill 3", STATE, "Factory"))
results.append(call("Factory: telemetry", "What is the temperature on RM-104?", STATE, "Factory"))
results.append(call("Factory: alarms", "Are there any active alarms?", STATE, "Factory"))
results.append(call("Factory: speed", "Set production speed to 60%", STATE, "Factory"))
results.append(call("Factory: stop machine", "Stop Silo Alpha", STATE, "Factory"))
results.append(call("Factory: metrics", "Show me OEE and production KPIs", STATE, "Factory"))
results.append(call("Factory: ack alarm", "Acknowledge alarm on RM-104", STATE, "Factory"))

# ── SOP Agent ──
print("\n" + "="*70)
print("SOP AGENT (RAG)")
print("="*70)
results.append(call("SOP: electrode mixing", "What is the SOP for electrode mixing?", None, "SOP"))
results.append(call("SOP: spill response", "What should I do if there is a chemical spill?", None, "SOP"))

# ── General Agent ──
print("\n" + "="*70)
print("GENERAL AGENT")
print("="*70)
results.append(call("General: greeting", "Hello, who are you?", None, "General"))

# ── Summary ──
passed = sum(results)
total = len(results)
print(f"\n\n{'='*70}")
print(f"RESULTS: {passed}/{total} passed")
if passed == total:
    print("ALL TESTS PASSED")
else:
    print(f"FAILURES: {total - passed}")
print("="*70)
