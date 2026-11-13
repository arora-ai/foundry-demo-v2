"""
RAG Agent - Official LangChain Pattern (2025) with Foundry Local

Based on: https://python.langchain.com/docs/tutorials/rag/

This implements the recommended LangChain RAG architecture:
1. Indexing: Load → Split → Embed → Store
2. Retrieval: Use retriever as a tool OR chain with context injection
3. Generation: Foundry Local LLM via langchain-openai

AIRGAPPED MODE: This module runs completely offline without internet access.
Embeddings are loaded from local cache using sentence-transformers with local_files_only=True.
"""
import logging
import os
from pathlib import Path
from typing import Dict, Any, List, Optional

# Set offline mode BEFORE importing any HuggingFace-related packages
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

# Foundry Local configuration
FOUNDRY_LOCAL_BASE_URL = "http://127.0.0.1:51280/v1"
FOUNDRY_LOCAL_DEFAULT_MODEL = "qwen2.5-0.5b-instruct-generic-cpu:4"


class LocalSentenceTransformerEmbeddings(Embeddings):
    """
    LangChain-compatible embeddings wrapper for local SentenceTransformer.
    Runs completely offline without any network calls.
    """
    
    def __init__(self, model):
        """Initialize with a pre-loaded SentenceTransformer model."""
        self.model = model
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents."""
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding.tolist()


class LangChainRAGV2:
    """
    Official LangChain RAG implementation following the recommended patterns.
    
    Architecture:
    ┌─────────────────────────────────────────────────────────┐
    │                     INDEXING PIPELINE                   │
    │  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐ │
    │  │  Load   │ → │  Split  │ → │  Embed  │ → │  Store  │ │
    │  │ (Docs)  │   │ (Chunks)│   │ (Vectors)│   │ (FAISS)│ │
    │  └─────────┘   └─────────┘   └─────────┘   └─────────┘ │
    └─────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────┐
    │                   RETRIEVAL OPTIONS                     │
    │                                                         │
    │  Option 1: RAG Agent (Flexible)                        │
    │  ┌─────────────────────────────────────────────────┐   │
    │  │ LLM decides when to call retrieve_context tool  │   │
    │  │ - Good for conversational agents                │   │
    │  │ - Multiple retrieval calls possible             │   │
    │  └─────────────────────────────────────────────────┘   │
    │                                                         │
    │  Option 2: RAG Chain (Fast)                            │
    │  ┌─────────────────────────────────────────────────┐   │
    │  │ Always retrieve → inject context → LLM response │   │
    │  │ - Single LLM call                               │   │
    │  │ - Lower latency                                 │   │
    │  └─────────────────────────────────────────────────┘   │
    └─────────────────────────────────────────────────────────┘
    """
    
    def __init__(
        self,
        knowledge_base_path: Optional[Path] = None,
        embedding_model: str = "all-MiniLM-L6-v2",
        model: str = FOUNDRY_LOCAL_DEFAULT_MODEL,
        foundry_base_url: str = FOUNDRY_LOCAL_BASE_URL,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.knowledge_base_path = knowledge_base_path or Path("knowledge_base/documents")
        self.embedding_model = embedding_model
        self.model = model
        self.foundry_base_url = foundry_base_url
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # FAISS persistence path
        self._faiss_index_path = self.knowledge_base_path.parent / "faiss_index"
        
        # Initialize embeddings (runs fully locally - AIRGAPPED MODE)
        from sentence_transformers import SentenceTransformer
        
        logger.info(f"🔒 Loading embeddings in AIRGAPPED mode...")
        try:
            # Try loading from cache with local_files_only
            self._st_model = SentenceTransformer(
                self.embedding_model,
                device='cpu',
                local_files_only=True  # CRITICAL: Don't try to download
            )
            logger.info(f"✅ Embeddings loaded from local cache (model: {self.embedding_model})")
        except Exception as e:
            logger.error(f"❌ Failed to load embeddings locally: {e}")
            logger.error("💡 Run this once with internet to download the model, then it works offline")
            raise RuntimeError(
                f"Embedding model '{self.embedding_model}' not found in local cache. "
                "Please run once with internet to download, or use a pre-downloaded model."
            )
        
        # Wrap in LangChain-compatible interface
        self._embeddings = LocalSentenceTransformerEmbeddings(self._st_model)
        
        # Initialize LLM (Foundry Local via OpenAI-compatible API)
        # max_tokens controls response length (and thus generation time)
        # timeout prevents hanging on slow responses
        self._llm = ChatOpenAI(
            base_url=self.foundry_base_url,
            api_key="not-needed",  # Foundry Local doesn't need API key
            model=self.model,
            temperature=0.7,
            max_tokens=300,  # Reduced for faster responses
            timeout=60,  # 60 second timeout
        )
        
        # Initialize text splitter (needed for both indexing and adding documents)
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        # Vector store (lazy loaded)
        self._vector_store = None
        self._indexed = False
        
    # =========================================================================
    # INDEXING PIPELINE (Step 1)
    # =========================================================================
    
    def _load_documents(self) -> List[Document]:
        """
        Step 1a: Load documents using LangChain DocumentLoaders.
        
        Supports: PDF, TXT, MD (easily extensible)
        """
        all_docs = []
        
        if not self.knowledge_base_path.exists():
            logger.warning(f"Knowledge base not found: {self.knowledge_base_path}")
            return all_docs
        
        # Load PDFs
        for pdf_file in self.knowledge_base_path.glob("**/*.pdf"):
            try:
                loader = PyPDFLoader(str(pdf_file))
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source"] = pdf_file.name
                all_docs.extend(docs)
                logger.info(f"Loaded PDF: {pdf_file.name} ({len(docs)} pages)")
            except Exception as e:
                logger.warning(f"Failed to load PDF {pdf_file}: {e}")
        
        # Load text files (.txt, .md)
        for txt_file in self.knowledge_base_path.glob("**/*.txt"):
            try:
                loader = TextLoader(str(txt_file), encoding="utf-8")
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source"] = txt_file.name
                all_docs.extend(docs)
                logger.info(f"Loaded TXT: {txt_file.name}")
            except Exception as e:
                logger.warning(f"Failed to load TXT {txt_file}: {e}")
                
        for md_file in self.knowledge_base_path.glob("**/*.md"):
            try:
                loader = TextLoader(str(md_file), encoding="utf-8")
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source"] = md_file.name
                all_docs.extend(docs)
                logger.info(f"Loaded MD: {md_file.name}")
            except Exception as e:
                logger.warning(f"Failed to load MD {md_file}: {e}")
        
        return all_docs
    
    def _split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Step 1b: Split documents into chunks using RecursiveCharacterTextSplitter.
        
        This is the recommended splitter for generic text - it recursively
        splits on common separators (paragraphs, sentences, words) until
        chunks are the right size.
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True,  # Track position in original doc
            separators=["\n\n", "\n", ". ", " ", ""],  # Priority order
        )
        
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks")
        return chunks
    
    def _create_vector_store(self, chunks: List[Document]) -> None:
        """
        Step 1c & 1d: Embed chunks and store in FAISS vector store.
        Also persists to disk for fast loading on restart.
        """
        self._vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=self._embeddings
        )
        logger.info(f"Created FAISS vector store with {len(chunks)} vectors")
        
        # Persist to disk for fast loading
        self._save_index()
    
    def _save_index(self) -> None:
        """Save FAISS index to disk."""
        if self._vector_store:
            self._vector_store.save_local(str(self._faiss_index_path))
            logger.info(f"💾 Saved FAISS index to {self._faiss_index_path}")
    
    def _load_index(self) -> bool:
        """
        Try to load FAISS index from disk.
        Returns True if successful, False otherwise.
        """
        index_file = self._faiss_index_path / "index.faiss"
        if index_file.exists():
            try:
                logger.info(f"📂 Loading FAISS index from disk...")
                self._vector_store = FAISS.load_local(
                    str(self._faiss_index_path),
                    self._embeddings,
                    allow_dangerous_deserialization=True  # Required for FAISS
                )
                self._indexed = True
                logger.info(f"✅ Loaded FAISS index ({self._vector_store.index.ntotal} vectors)")
                return True
            except Exception as e:
                logger.warning(f"⚠️ Failed to load FAISS index: {e}")
                return False
        return False
    
    def index(self, force_reload: bool = False) -> int:
        """
        Run the full indexing pipeline: Load → Split → Embed → Store
        First tries to load existing index from disk.
        
        Returns:
            Number of chunks indexed (0 if loaded from disk)
        """
        if self._indexed and not force_reload:
            return 0
        
        # First, try to load existing index from disk
        if not force_reload and self._load_index():
            logger.info("🚀 Using cached FAISS index (fast load)")
            return 0
        
        # Step 1a: Load
        documents = self._load_documents()
        if not documents:
            logger.warning("No documents found to index")
            return 0
        
        # Step 1b: Split
        chunks = self._split_documents(documents)
        
        # Step 1c & 1d: Embed + Store (also saves to disk)
        self._create_vector_store(chunks)
        
        self._indexed = True
        return len(chunks)
    
    def add_documents(self, file_paths: List[str]) -> int:
        """
        Add new documents to existing index (incremental update).
        More efficient than full re-index when adding new files.
        
        Args:
            file_paths: List of paths to new document files
            
        Returns:
            Number of new chunks added
        """
        from langchain_community.document_loaders import PyPDFLoader
        
        all_new_chunks = []
        for file_path in file_paths:
            try:
                loader = PyPDFLoader(file_path)
                docs = loader.load()
                logger.info(f"Loaded new document: {Path(file_path).name} ({len(docs)} pages)")
                chunks = self._text_splitter.split_documents(docs)
                all_new_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
        
        if not all_new_chunks:
            return 0
        
        logger.info(f"Adding {len(all_new_chunks)} new chunks to index...")
        
        if self._vector_store is None:
            # No existing index, create new one
            self._create_vector_store(all_new_chunks)
        else:
            # Add to existing index
            self._vector_store.add_documents(all_new_chunks)
            self._save_index()
        
        self._indexed = True
        return len(all_new_chunks)
    
    # =========================================================================
    # RETRIEVAL TOOLS (Step 2 - Option 1: RAG Agent)
    # =========================================================================
    
    def get_retrieve_tool(self):
        """
        Get a LangChain tool for retrieval - used with RAG Agents.
        
        This is the official LangChain pattern using @tool decorator
        with response_format="content_and_artifact" to return both
        serialized content (for LLM) and raw documents (for metadata).
        """
        vector_store = self._vector_store
        
        @tool(response_format="content_and_artifact")
        def retrieve_context(query: str) -> tuple:
            """Retrieve relevant documents from the knowledge base to help answer questions."""
            if vector_store is None:
                return "No documents indexed yet.", []
            
            # Similarity search
            retrieved_docs = vector_store.similarity_search(query, k=4)
            
            # Serialize for LLM consumption
            serialized = "\n\n".join(
                f"Source: {doc.metadata.get('source', 'unknown')}\n"
                f"Content: {doc.page_content}"
                for doc in retrieved_docs
            )
            
            return serialized, retrieved_docs
        
        return retrieve_context
    
    # =========================================================================
    # RETRIEVAL (Step 2 - Option 2: RAG Chain / Direct Query)
    # =========================================================================
    
    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """
        Direct retrieval for RAG chains - always retrieves.
        
        Use this when you want to always include context in your prompt
        (faster, single LLM call).
        """
        if not self._indexed:
            self.index()
            
        if self._vector_store is None:
            return []
            
        return self._vector_store.similarity_search(query, k=k)
    
    def retrieve_with_scores(self, query: str, k: int = 4) -> List[tuple]:
        """
        Retrieve with relevance scores.
        """
        if not self._indexed:
            self.index()
            
        if self._vector_store is None:
            return []
            
        return self._vector_store.similarity_search_with_score(query, k=k)
    
    def get_retriever(self, search_kwargs: Optional[Dict] = None):
        """
        Get a LangChain Retriever object for use in LCEL chains.
        
        Example usage with LCEL:
            retriever = rag.get_retriever()
            chain = retriever | format_docs | prompt | llm | output_parser
        """
        if not self._indexed:
            self.index()
            
        return self._vector_store.as_retriever(
            search_kwargs=search_kwargs or {"k": 4}
        )
    
    # =========================================================================
    # HELPER: Build context for RAG Chain pattern
    # =========================================================================
    
    def build_context(self, query: str, k: int = 4) -> str:
        """
        Build context string from retrieved documents.
        
        Use this to inject context into your prompts for the RAG Chain pattern.
        """
        docs = self.retrieve(query, k=k)
        
        if not docs:
            return "No relevant documents found in the knowledge base."
        
        context_parts = []
        for doc in docs:
            source = doc.metadata.get("source", "unknown")
            context_parts.append(f"[Source: {source}]\n{doc.page_content}")
        
        return "\n\n---\n\n".join(context_parts)
    
    # =========================================================================
    # RAG CHAIN: Full LangChain RAG with Foundry Local LLM
    # =========================================================================
    
    def _format_docs(self, docs: List[Document]) -> str:
        """Format documents for prompt injection."""
        return "\n\n---\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
            for doc in docs
        )
    
    def get_rag_chain(self):
        """
        Get a full LCEL RAG chain using Foundry Local.
        
        This is the official LangChain pattern:
        retriever → format_docs → prompt → llm → output_parser
        
        Returns:
            A runnable chain that takes a question and returns an answer
        """
        if not self._indexed:
            self.index()
        
        # RAG prompt template
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that answers questions based on the provided context.
If the context doesn't contain relevant information, say so clearly.
Always cite the source when possible.

CONTEXT:
{context}"""),
            ("human", "{question}")
        ])
        
        # Build the LCEL chain
        retriever = self.get_retriever({"k": 4})
        
        chain = (
            {"context": retriever | self._format_docs, "question": RunnablePassthrough()}
            | prompt
            | self._llm
            | StrOutputParser()
        )
        
        return chain
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        Execute a RAG query using the full LangChain chain with Foundry Local.
        
        This is the recommended way to query - uses LCEL chain:
        1. Retrieves relevant documents
        2. Formats context
        3. Sends to Foundry Local LLM
        4. Returns structured response
        
        Args:
            question: The user's question
            
        Returns:
            Dict with 'answer', 'sources', and 'documents'
        """
        if not self._indexed:
            self.index()
        
        # Get relevant documents for source tracking
        docs = self.retrieve(question, k=4)
        sources = list(set(doc.metadata.get("source", "unknown") for doc in docs))
        
        # Run the chain
        chain = self.get_rag_chain()
        answer = chain.invoke(question)
        
        return {
            "answer": answer,
            "sources": sources,
            "documents": docs,
        }
    
    def invoke(self, question: str) -> str:
        """
        Simple interface - just returns the answer string.
        
        Args:
            question: The user's question
            
        Returns:
            Answer string from Foundry Local
        """
        result = self.query(question)
        return result["answer"]


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_rag_index(
    knowledge_base_path: str = "knowledge_base/documents",
    embedding_model: str = "all-MiniLM-L6-v2",
    model: str = FOUNDRY_LOCAL_DEFAULT_MODEL,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> LangChainRAGV2:
    """
    Factory function to create and index a RAG system with Foundry Local.
    
    Example:
        rag = create_rag_index("./my_docs")
        answer = rag.invoke("What is our remote work policy?")
        
        # Or with full details
        result = rag.query("What AI tools are approved?")
        print(result['answer'])
        print(result['sources'])
    """
    rag = LangChainRAGV2(
        knowledge_base_path=Path(knowledge_base_path),
        embedding_model=embedding_model,
        model=model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    rag.index()
    return rag
