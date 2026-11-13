"""Quick test of the Factory Agent through the API."""
import urllib.request, json

def test(label, msg, factory_state=None):
    payload = {"message": msg, "session_id": "factory-test"}
    if factory_state:
        payload["factory_state"] = factory_state
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8000/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    resp = urllib.request.urlopen(req, timeout=600)
    data = json.loads(resp.read())
    print(f"\n{'='*60}")
    print(f"TEST: {label}")
    print(f"Agent: {data['agent']}")
    print(f"Actions: {data.get('actions', [])}")
    print(f"Response:\n{data['response'][:400]}")

# Sample factory state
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

test("1. Status overview", "What is the status of all machines?", STATE)
test("2. Start machine", "Start Roller Mill 3", STATE)
test("3. Telemetry", "What is the temperature on RM-104?", STATE)
test("4. Metrics/OEE", "What is our OEE?", STATE)
test("5. Alarms", "Are there any active alarms?", STATE)
test("6. Speed control", "Set production speed to 60%", STATE)
test("7. Stop machine", "Stop Silo Alpha", STATE)

print("\n\nAll tests complete!")
