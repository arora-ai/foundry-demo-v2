"""
Demo: Official LangChain RAG Patterns

Shows both approaches:
1. RAG Agent (retrieval as tool - flexible)
2. RAG Chain (always retrieve - fast)
"""
from agents.langchain_rag_v2 import create_rag_index
from openai import OpenAI

# Initialize Foundry Local client
client = OpenAI(
    base_url="http://127.0.0.1:51280/v1",
    api_key="not-needed"
)
MODEL = "qwen2.5-0.5b-instruct-generic-cpu:4"

print("=" * 70)
print("Official LangChain RAG Patterns Demo")
print("=" * 70)
print()

# Create and index the RAG system
print("📚 Indexing documents...")
rag = create_rag_index("knowledge_base/documents")
print()

# =============================================================================
# PATTERN 1: RAG Agent (Tool-based retrieval)
# =============================================================================
print("-" * 70)
print("PATTERN 1: RAG Agent (Flexible - LLM decides when to search)")
print("-" * 70)
print()
print("In this pattern, retrieval is a TOOL that the LLM can call.")
print("Good for: Conversational agents, multi-turn queries")
print()

# Get the retrieval tool
retrieve_tool = rag.get_retrieve_tool()

# Simulate what the tool returns
query1 = "What is the remote work policy?"
print(f"Query: {query1}")
print()

# Call the tool directly (in real agent, LLM would call this)
result = retrieve_tool.invoke(query1)
# For content_and_artifact tools, result is a tuple (content, artifact)
if isinstance(result, tuple):
    context, raw_docs = result
else:
    context = result
    raw_docs = rag.retrieve(query1)
    
print(f"📄 Retrieved {len(raw_docs)} documents")
print(f"Sources: {[d.metadata.get('source') for d in raw_docs]}")
print()

# =============================================================================
# PATTERN 2: RAG Chain (Always retrieve, single LLM call)
# =============================================================================
print("-" * 70)
print("PATTERN 2: RAG Chain (Fast - always retrieves, single LLM call)")  
print("-" * 70)
print()
print("In this pattern, we ALWAYS retrieve context and inject into prompt.")
print("Good for: Fast responses, simple Q&A, predictable behavior")
print()

query2 = "What AI tools are approved for use?"
print(f"Query: {query2}")
print()

# Build context (always retrieve)
context = rag.build_context(query2, k=3)
print(f"📄 Built context from knowledge base")
print()

# Create prompt with injected context
messages = [
    {
        "role": "system",
        "content": f"""You are a helpful assistant. Answer questions based on the following context.
If the context doesn't contain relevant information, say so.

CONTEXT:
{context}"""
    },
    {
        "role": "user", 
        "content": query2
    }
]

# Single LLM call with context
print("🤖 LLM Response:")
response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    max_tokens=300
)
print(response.choices[0].message.content)
print()

# =============================================================================
# COMPARISON
# =============================================================================
print("=" * 70)
print("COMPARISON: RAG Agent vs RAG Chain")
print("=" * 70)
print()
print("┌─────────────────┬─────────────────────────┬──────────────────────────┐")
print("│                 │ RAG Agent (Tool)        │ RAG Chain (Inject)       │")
print("├─────────────────┼─────────────────────────┼──────────────────────────┤")
print("│ LLM Calls       │ 2+ (decide + respond)   │ 1 (always)               │")
print("│ Latency         │ Higher                  │ Lower                    │")
print("│ Flexibility     │ LLM decides when search │ Always searches          │")
print("│ Multi-search    │ Yes                     │ No                       │")
print("│ Best for        │ Complex conversations   │ Simple Q&A               │")
print("└─────────────────┴─────────────────────────┴──────────────────────────┘")
print()
print("Both patterns use the SAME indexing pipeline:")
print("  Load → Split → Embed → Store (FAISS)")
print()
print("This is the OFFICIAL LangChain RAG architecture!")
