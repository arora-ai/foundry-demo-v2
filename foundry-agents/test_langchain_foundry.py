"""
Test: LangChain RAG v2 with Foundry Local LLM

This demonstrates the full LangChain RAG pipeline using Foundry Local:
- HuggingFace embeddings (local)
- FAISS vector store (local)
- Foundry Local LLM via langchain-openai ChatOpenAI
"""
from agents.langchain_rag_v2 import create_rag_index, LangChainRAGV2

print("=" * 70)
print("LangChain RAG v2 with Foundry Local LLM")
print("=" * 70)
print()

# Show the architecture
print("Architecture:")
print("┌─────────────────────────────────────────────────────────────────┐")
print("│  Embeddings: HuggingFace all-MiniLM-L6-v2 (LOCAL)              │")
print("│  Vector DB:  FAISS (LOCAL)                                     │")
print("│  LLM:        Foundry Local qwen2.5-0.5b (LOCAL @ port 51280)   │")
print("└─────────────────────────────────────────────────────────────────┘")
print()

# Create and index
print("📚 Creating RAG index with Foundry Local...")
rag = create_rag_index(
    knowledge_base_path="knowledge_base/documents",
    model="qwen2.5-0.5b-instruct-generic-cpu:4"  # Foundry Local model
)
print("✅ Indexed documents")
print()

# Test queries using the full chain
queries = [
    "What is the remote work policy?",
    "What AI tools are approved for use?",
    "What is Project Alpha about?",
]

for i, question in enumerate(queries, 1):
    print(f"{'─' * 70}")
    print(f"Query {i}: {question}")
    print(f"{'─' * 70}")
    
    # Use the query method for full details
    result = rag.query(question)
    
    print(f"\n🤖 Answer (from Foundry Local):")
    print(result["answer"])
    print(f"\n📄 Sources: {result['sources']}")
    print()

# Show the chain composition
print("=" * 70)
print("LangChain LCEL Chain Composition:")
print("=" * 70)
print("""
rag.get_rag_chain() returns:

┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Retriever  │ ──► │ Format Docs  │ ──► │    Prompt    │ ──► │  Foundry LLM │
│   (FAISS)    │     │              │     │  (Template)  │     │  (ChatOpenAI)│
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
                                                                      │
                                                                      ▼
                                                               ┌──────────────┐
                                                               │ StrOutputParser│
                                                               └──────────────┘

Chain code:
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm  # ChatOpenAI(base_url="http://127.0.0.1:51280/v1")
        | StrOutputParser()
    )
""")

print("\n✅ Full LangChain RAG with Foundry Local working!")
