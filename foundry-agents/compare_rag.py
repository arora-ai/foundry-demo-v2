"""
RAG Agent Comparison: Custom vs LangChain
"""
import time
from agents.rag_agent import RAGAgent  # Original custom implementation
from agents.langchain_rag_agent import LangChainRAGAgent  # New LangChain version

print("=" * 60)
print("RAG Agent Comparison: Custom vs LangChain")
print("=" * 60)
print()

# Test query
query = "What is the policy on using AI tools?"

# Custom RAG Agent
print("--- Custom RAG Agent ---")
start = time.time()
custom_agent = RAGAgent(model="qwen2.5-0.5b-instruct-generic-cpu:4")
custom_agent.load_documents()
response1 = custom_agent.execute(query)
custom_time = time.time() - start
print(f"Time: {custom_time:.2f}s")
print(f"Sources: {response1.metadata.get('sources', [])}")
print(f"Answer: {response1.content[:300]}...")
print()

# LangChain RAG Agent  
print("--- LangChain RAG Agent ---")
start = time.time()
lc_agent = LangChainRAGAgent(model="qwen2.5-0.5b-instruct-generic-cpu:4")
lc_agent.load_documents()
response2 = lc_agent.execute(query)
lc_time = time.time() - start
print(f"Time: {lc_time:.2f}s")
print(f"Sources: {response2.metadata.get('sources', [])}")
print(f"Answer: {response2.content[:300]}...")
print()

print("=" * 60)
print("Comparison Summary")
print("=" * 60)
print(f"Custom RAG:    {custom_time:.2f}s")
print(f"LangChain RAG: {lc_time:.2f}s")
print()
print("LangChain Advantages:")
print("  - Mature document loaders (PDF, DOCX, HTML, etc.)")
print("  - RecursiveCharacterTextSplitter for smart chunking")
print("  - FAISS vector store with optimized indexing")
print("  - Easy to swap out components (embeddings, vector stores)")
print("  - Built-in retriever patterns for RAG chains")
