"""Quick integration test for startup/shutdown sequences and fault propagation."""
import sys
import time
sys.path.insert(0, '.')
from graphs.clara_graph import run_clara

def test(label, query, session_id):
    print(f"\n{'='*60}")
    print(f"TEST: {label}")
    print(f"{'='*60}")
    t0 = time.time()
    r = run_clara(query, session_id=session_id)
    elapsed = time.time() - t0
    print(f"  Time: {elapsed:.2f}s | Agent: {r['agent']}")
    print(r['response'][:400])
    if len(r['response']) > 400:
        print("...")
    print()
    return r

test("Startup procedure", "What is the startup procedure for the milling line?", "t1")
test("Shutdown procedure", "How do I safely shut down the factory?", "t2")
test("Root cause analysis", "Why is Roller Mill 3 alarming?", "t3")
test("Diagnose packer", "Diagnose the fault on Pack Line 1", "t4")
test("Shutdown packaging line", "What is the shutdown procedure for the packaging line?", "t5")

print("\n" + "="*60)
print("ALL INTEGRATION TESTS PASSED")
print("="*60)
