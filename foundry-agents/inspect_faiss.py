"""
FAISS Vector Store Inspector

Run this script to see all chunks stored in FAISS after indexing.
"""
import sys
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from agents.langchain_rag_v2 import LangChainRAGV2

def inspect_faiss_store():
    """Inspect all chunks stored in the FAISS vector store."""
    
    print("=" * 80)
    print("FAISS VECTOR STORE INSPECTOR")
    print("=" * 80)
    
    # Initialize RAG (same settings as backend)
    rag = LangChainRAGV2(
        knowledge_base_path=Path("knowledge_base/documents"),
        chunk_size=1000,
        chunk_overlap=200
    )
    
    # Index documents
    print("\n📚 Indexing documents...")
    num_chunks = rag.index()
    print(f"✅ Indexed {num_chunks} chunks\n")
    
    if num_chunks == 0:
        print("❌ No documents found in knowledge_base/documents/")
        return
    
    # Access the vector store internals
    vector_store = rag._vector_store
    
    if vector_store is None:
        print("❌ Vector store not initialized")
        return
    
    # Get all documents from FAISS
    # FAISS stores documents in docstore
    docstore = vector_store.docstore
    index_to_docstore_id = vector_store.index_to_docstore_id
    
    print("=" * 80)
    print(f"CHUNKING METHOD: RecursiveCharacterTextSplitter")
    print(f"  - chunk_size: {rag.chunk_size} characters")
    print(f"  - chunk_overlap: {rag.chunk_overlap} characters")
    print(f"  - separators: ['\\n\\n', '\\n', '. ', ' ', '']")
    print("=" * 80)
    
    print(f"\n📊 TOTAL CHUNKS: {len(index_to_docstore_id)}")
    print(f"📊 EMBEDDING MODEL: {rag.embedding_model}")
    print(f"📊 VECTOR DIMENSIONS: {vector_store.index.d}")
    print("=" * 80)
    
    # Group chunks by source document
    chunks_by_source = {}
    for idx, doc_id in index_to_docstore_id.items():
        doc = docstore.search(doc_id)
        source = doc.metadata.get("source", "unknown")
        if source not in chunks_by_source:
            chunks_by_source[source] = []
        chunks_by_source[source].append((idx, doc))
    
    print(f"\n📁 DOCUMENTS: {len(chunks_by_source)}")
    for source, chunks in chunks_by_source.items():
        print(f"  - {source}: {len(chunks)} chunks")
    
    print("\n" + "=" * 80)
    print("CHUNK DETAILS")
    print("=" * 80)
    
    for source, chunks in chunks_by_source.items():
        print(f"\n📄 SOURCE: {source}")
        print("-" * 60)
        
        for idx, doc in chunks[:5]:  # Show first 5 chunks per document
            content = doc.page_content
            metadata = doc.metadata
            
            # Truncate content for display
            display_content = content[:200] + "..." if len(content) > 200 else content
            display_content = display_content.replace("\n", " ")
            
            print(f"\n  🔹 Chunk #{idx}")
            print(f"     Page: {metadata.get('page', 'N/A')}")
            print(f"     Start Index: {metadata.get('start_index', 'N/A')}")
            print(f"     Length: {len(content)} chars")
            print(f"     Preview: {display_content}")
        
        if len(chunks) > 5:
            print(f"\n  ... and {len(chunks) - 5} more chunks from this document")

    print("\n" + "=" * 80)
    print("HOW CHUNKING WORKS")
    print("=" * 80)
    print("""
RecursiveCharacterTextSplitter splits text recursively using these separators:

1. First tries to split on "\\n\\n" (paragraphs)
2. If chunks still too big, splits on "\\n" (lines)  
3. If still too big, splits on ". " (sentences)
4. If still too big, splits on " " (words)
5. Last resort: splits on "" (characters)

This preserves semantic meaning by keeping related text together.

Example:
┌─────────────────────────────────────────────────────┐
│ Original Document (3000 chars)                      │
├─────────────────────────────────────────────────────┤
│ Paragraph 1... (800 chars)                          │
│                                                     │
│ Paragraph 2... (1200 chars)                         │
│                                                     │
│ Paragraph 3... (1000 chars)                         │
└─────────────────────────────────────────────────────┘
                        ↓
                  chunk_size=1000
                  chunk_overlap=200
                        ↓
┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│  Chunk 1     │ │  Chunk 2     │ │  Chunk 3     │ │  Chunk 4     │
│  (800 chars) │ │  (1000 chars)│ │  (1000 chars)│ │  (600 chars) │
│  Para 1      │ │  Para 2 start│ │  Para 2 end  │ │  Para 3      │
│              │ │  + overlap   │ │  + Para 3    │ │              │
└──────────────┘ └──────────────┘ └──────────────┘ └──────────────┘
                      ↑___overlap___↑

The 200-char overlap ensures context isn't lost at chunk boundaries.
""")


if __name__ == "__main__":
    inspect_faiss_store()
