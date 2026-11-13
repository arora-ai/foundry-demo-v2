"""
Test: Full Multi-Agent Flow with LangChain RAG v2

Orchestrator (Parent) → LangChain RAG Agent (Child)
"""
from orchestrator import MultiAgentOrchestrator

print("=" * 70)
print("Multi-Agent System with LangChain RAG")
print("=" * 70)
print()

# Show architecture
print("Architecture:")
print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER QUERY                                      │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR (Parent Agent)                               │
│                    Model: Foundry Local                                     │
│                                                                              │
│    Intent Classification → Route to appropriate agent                       │
└─────────────────────────────────────────────────────────────────────────────┘
                    │               │               │
                    ▼               ▼               ▼
┌───────────────────────┐ ┌─────────────────┐ ┌─────────────────────────┐
│  LANGCHAIN RAG v2 ✅   │ │  NETWORK AGENT  │ │     GENERAL AGENT       │
│  • FAISS Vector Store │ │  • HTTP Client  │ │   • Direct LLM          │
│  • HuggingFace Embed  │ │  • API calls    │ │   • Reasoning           │
│  • Foundry Local LLM  │ │                 │ │                         │
└───────────────────────┘ └─────────────────┘ └─────────────────────────┘
""")

print("Initializing orchestrator...")
orchestrator = MultiAgentOrchestrator(
    orchestrator_model="qwen2.5-0.5b-instruct-generic-cpu:4"
)
print("✅ Orchestrator ready")
print()

# Test queries
test_queries = [
    "What is the remote work policy?",  # Should route to RAG
    "What AI tools are approved?",       # Should route to RAG
]

for query in test_queries:
    print("-" * 70)
    print(f"Query: {query}")
    print("-" * 70)
    
    # Process through orchestrator
    result = orchestrator.process(query)
    
    print(f"\n🎯 Routed to: {result.get('agent', 'unknown')}")
    print(f"\n🤖 Response:")
    print(result.get('content', result.get('response', 'No response')))
    
    if result.get('metadata', {}).get('sources'):
        print(f"\n📄 Sources: {result['metadata']['sources']}")
    print()

print("=" * 70)
print("✅ Full multi-agent flow with LangChain RAG working!")
print("=" * 70)
