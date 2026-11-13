#!/usr/bin/env python3
"""
Quick test script for RAG Agent
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from agents.rag_agent import RAGAgent

def test_rag():
    print("=" * 60)
    print("RAG AGENT TEST")
    print("=" * 60)
    
    # Initialize RAG agent with the smaller model (faster for testing)
    print("\n1. Initializing RAG Agent...")
    rag_agent = RAGAgent(
        model="qwen2.5-0.5b-instruct-generic-cpu:4",
        knowledge_base_path=Path("knowledge_base/documents")
    )
    
    # Load documents
    print("\n2. Loading documents from knowledge base...")
    num_chunks = rag_agent.load_documents()
    print(f"   Loaded {num_chunks} document chunks")
    
    # List available documents
    print("\n3. Available documents:")
    docs_result = rag_agent._list_documents()
    print(docs_result)
    
    # Test searches
    test_queries = [
        "What is Project Alpha about?",
        "What are the internal API endpoints?",
        "What is the AI usage policy for confidential data?",
    ]
    
    print("\n4. Testing RAG queries...")
    for query in test_queries:
        print(f"\n{'─' * 50}")
        print(f"📝 Query: {query}")
        print("─" * 50)
        
        # Search for relevant documents
        search_results = rag_agent.vector_store.search(query, top_k=2)
        
        if search_results:
            print(f"🔍 Found {len(search_results)} relevant chunks:")
            for i, result in enumerate(search_results, 1):
                print(f"   [{i}] Source: {result['source']} (score: {result['score']:.3f})")
                preview = result['content'][:150].replace('\n', ' ')
                print(f"       Preview: {preview}...")
        
        # Get full response from LLM
        print("\n💬 Generating answer...")
        response = rag_agent.execute(query)
        
        if response.success:
            print(f"✅ Answer: {response.content[:500]}...")
            if response.metadata:
                print(f"   Sources: {response.metadata.get('sources', [])}")
        else:
            print(f"❌ Error: {response.error}")
    
    print("\n" + "=" * 60)
    print("RAG TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    test_rag()
