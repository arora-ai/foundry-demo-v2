"""
Quick Test: Orchestrator → LangChain RAG Flow

Shows the flow without heavy imports.
"""
print("=" * 70)
print("Multi-Agent Flow: Orchestrator → LangChain RAG")
print("=" * 70)
print()

print("""
UPDATED ARCHITECTURE:

┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER QUERY                                      │
│                    "What is the remote work policy?"                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR (Parent Agent)                               │
│                    Model: Foundry Local (qwen2.5)                           │
│                                                                              │
│    1. Receives user query                                                   │
│    2. Uses tool-calling to classify intent                                  │
│    3. Calls: route_to_rag_agent(query, reasoning)                          │
└─────────────────────────────────────────────────────────────────────────────┘
                    │
                    │  Intent: "document search" → route_to_rag_agent
                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                   LANGCHAIN RAG v2 (Child Agent) ✅                         │
│                                                                              │
│    ┌─────────────────────────────────────────────────────────────────────┐  │
│    │  LCEL Chain (LangChain Expression Language):                        │  │
│    │                                                                      │  │
│    │  Retriever → Format Docs → Prompt Template → ChatOpenAI → Output   │  │
│    │   (FAISS)                                    (Foundry Local)        │  │
│    └─────────────────────────────────────────────────────────────────────┘  │
│                                                                              │
│    Components:                                                              │
│    • Embeddings: HuggingFace all-MiniLM-L6-v2 (LOCAL)                      │
│    • Vector Store: FAISS (LOCAL)                                           │
│    • LLM: ChatOpenAI → Foundry Local (port 51280)                         │
│    • Text Splitter: RecursiveCharacterTextSplitter                        │
└─────────────────────────────────────────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            RESPONSE                                          │
│    {                                                                        │
│      "answer": "Employees may work remotely up to 3 days per week...",     │
│      "sources": ["employee_handbook.pdf", "ai_policy.md"],                 │
│      "agent": "rag_agent (LangChain)"                                      │
│    }                                                                        │
└─────────────────────────────────────────────────────────────────────────────┘


ROUTING LOGIC (in orchestrator.py):

    def _build_tool_executors(self):
        return {
            "route_to_rag_agent": self._execute_rag_agent,  # → LangChain RAG v2
            "route_to_network_agent": ...,
            "route_to_general_agent": ...,
        }
    
    def _execute_rag_agent(self, query, reasoning):
        # Uses LangChain RAG v2 with Foundry Local
        result = self.rag.query(query)  # ← LangChain LCEL chain
        return {
            "agent": "rag_agent (LangChain)",
            "content": result["answer"],
            "sources": result["sources"],
        }


FILES INVOLVED:

1. orchestrator.py
   └── MultiAgentOrchestrator
       ├── self.rag = LangChainRAGV2(...)  # NEW: LangChain RAG
       └── _execute_rag_agent() → self.rag.query()

2. agents/langchain_rag_v2.py
   └── LangChainRAGV2
       ├── _llm = ChatOpenAI(base_url=Foundry Local)
       ├── get_rag_chain() → LCEL chain
       └── query(question) → {"answer": ..., "sources": ...}
""")

print("=" * 70)
print("Testing LangChain RAG directly (faster startup)...")
print("=" * 70)

# Test just the RAG component
from agents.langchain_rag_v2 import create_rag_index

print("\n📚 Loading LangChain RAG v2...")
rag = create_rag_index(
    knowledge_base_path="knowledge_base/documents",
    model="qwen2.5-0.5b-instruct-generic-cpu:4"
)

print("\n🔍 Query: What is the remote work policy?")
result = rag.query("What is the remote work policy?")

print(f"\n🤖 Answer (from Foundry Local via LangChain):")
print(result["answer"])
print(f"\n📄 Sources: {result['sources']}")

print("\n" + "=" * 70)
print("✅ Flow: Orchestrator → LangChain RAG v2 → Foundry Local")
print("=" * 70)
