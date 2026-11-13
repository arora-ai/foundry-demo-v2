"""
RAG Agent - Using LangChain for document processing and retrieval
"""
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

from .base_agent import BaseAgent, AgentResponse

logger = logging.getLogger(__name__)


class LangChainRAGAgent(BaseAgent):
    """
    RAG Agent using LangChain for document loading, chunking, and retrieval.
    
    This leverages LangChain's mature ecosystem:
    - Document Loaders: PDF, DOCX, TXT, MD, JSON, etc.
    - Text Splitters: RecursiveCharacterTextSplitter
    - Vector Stores: FAISS or Chroma
    - Embeddings: HuggingFace or OpenAI compatible
    """
    
    def __init__(
        self,
        name: str = "RAG Agent",
        description: str = "Search and retrieve information from local documents using LangChain",
        model: str = "phi-3-mini-4k",
        knowledge_base_path: Optional[Path] = None,
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        **kwargs
    ):
        self.knowledge_base_path = knowledge_base_path or Path("knowledge_base/documents")
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # LangChain components (lazy loaded)
        self._vectorstore = None
        self._embeddings = None
        self._documents_loaded = False
        
        super().__init__(name=name, description=description, model=model, **kwargs)
        
    def _register_tools(self) -> None:
        """Register RAG-specific tools"""
        self.add_tool(
            name="search_documents",
            description="Search through the local knowledge base for relevant documents",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant documents"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default: 5)",
                        "default": 5
                    }
                },
                "required": ["query"]
            },
            executor=self._search_documents
        )
        
        self.add_tool(
            name="list_documents",
            description="List all documents available in the knowledge base",
            parameters={
                "type": "object",
                "properties": {},
                "required": []
            },
            executor=self._list_documents
        )
        
    def _get_embeddings(self):
        """Get or create embeddings model"""
        if self._embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings
            
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            logger.info(f"Loaded embeddings model: {self.embedding_model}")
            
        return self._embeddings
    
    def _load_documents_with_langchain(self) -> List[Any]:
        """
        Load documents using LangChain document loaders.
        
        Supports: PDF, DOCX, TXT, MD, JSON, CSV, HTML
        """
        from langchain_community.document_loaders import (
            PyPDFLoader,
            Docx2txtLoader,
            TextLoader,
            JSONLoader,
            UnstructuredMarkdownLoader,
            DirectoryLoader,
        )
        
        all_docs = []
        
        if not self.knowledge_base_path.exists():
            logger.warning(f"Knowledge base path does not exist: {self.knowledge_base_path}")
            return all_docs
        
        # Load different file types
        loaders_config = [
            ("**/*.pdf", PyPDFLoader, {}),
            ("**/*.txt", TextLoader, {"encoding": "utf-8"}),
            ("**/*.md", UnstructuredMarkdownLoader, {}),
            ("**/*.docx", Docx2txtLoader, {}),
        ]
        
        for glob_pattern, loader_cls, loader_kwargs in loaders_config:
            try:
                # Find files matching pattern
                files = list(self.knowledge_base_path.glob(glob_pattern))
                
                for file_path in files:
                    try:
                        loader = loader_cls(str(file_path), **loader_kwargs)
                        docs = loader.load()
                        
                        # Add source metadata
                        for doc in docs:
                            doc.metadata["source"] = file_path.name
                            doc.metadata["file_path"] = str(file_path)
                            
                        all_docs.extend(docs)
                        logger.info(f"Loaded {len(docs)} pages from {file_path.name}")
                        
                    except Exception as e:
                        logger.warning(f"Failed to load {file_path}: {e}")
                        
            except Exception as e:
                logger.warning(f"Error with pattern {glob_pattern}: {e}")
                
        return all_docs
    
    def _chunk_documents(self, documents: List[Any]) -> List[Any]:
        """
        Split documents into chunks using LangChain text splitter.
        """
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks")
        
        return chunks
    
    def _create_vectorstore(self, chunks: List[Any]):
        """
        Create FAISS vector store from document chunks.
        """
        from langchain_community.vectorstores import FAISS
        
        embeddings = self._get_embeddings()
        
        self._vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )
        
        logger.info(f"Created FAISS vector store with {len(chunks)} chunks")
        
    def load_documents(self, force_reload: bool = False) -> int:
        """
        Load and index all documents using LangChain pipeline.
        
        Pipeline:
        1. Load documents (PDF, DOCX, TXT, MD) with LangChain loaders
        2. Chunk documents with RecursiveCharacterTextSplitter
        3. Create embeddings with HuggingFace
        4. Store in FAISS vector store
        
        Returns:
            Number of chunks indexed
        """
        if self._documents_loaded and not force_reload:
            return self._num_chunks if hasattr(self, '_num_chunks') else 0
            
        # Step 1: Load documents
        logger.info("Loading documents with LangChain...")
        documents = self._load_documents_with_langchain()
        
        if not documents:
            logger.warning("No documents loaded")
            return 0
            
        # Step 2: Chunk documents
        logger.info("Chunking documents...")
        chunks = self._chunk_documents(documents)
        
        # Step 3 & 4: Create embeddings and vector store
        logger.info("Creating vector store...")
        self._create_vectorstore(chunks)
        
        self._documents_loaded = True
        self._num_chunks = len(chunks)
        return len(chunks)
    
    def _search_documents(self, query: str, top_k: int = 5) -> str:
        """Tool: Search documents using LangChain retriever"""
        import json
        
        self.load_documents()
        
        if not self._vectorstore:
            return json.dumps({"status": "error", "message": "No documents loaded"})
        
        # Use similarity search with scores
        results = self._vectorstore.similarity_search_with_score(query, k=top_k)
        
        if not results:
            return json.dumps({"status": "no_results", "message": "No relevant documents found"})
        
        formatted_results = []
        for doc, score in results:
            formatted_results.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "score": float(1 - score),  # Convert distance to similarity
                "metadata": doc.metadata
            })
            
        return json.dumps({
            "status": "success",
            "query": query,
            "results": formatted_results
        }, indent=2)
    
    def _list_documents(self) -> str:
        """Tool: List all available documents"""
        import json
        
        if not self.knowledge_base_path.exists():
            return json.dumps({"status": "error", "message": "Knowledge base path not found"})
        
        files = []
        supported_extensions = [".pdf", ".txt", ".md", ".docx", ".json"]
        
        for file_path in self.knowledge_base_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                files.append({
                    "name": file_path.name,
                    "size": file_path.stat().st_size,
                    "type": file_path.suffix
                })
                
        return json.dumps({
            "status": "success",
            "document_count": len(files),
            "documents": files
        }, indent=2)
    
    def get_retriever(self, search_kwargs: Optional[Dict] = None):
        """
        Get a LangChain retriever for use in chains.
        
        Returns:
            LangChain retriever object
        """
        self.load_documents()
        
        if not self._vectorstore:
            raise ValueError("No documents loaded")
            
        return self._vectorstore.as_retriever(
            search_kwargs=search_kwargs or {"k": 5}
        )
    
    def execute(self, query: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Execute a RAG query using LangChain retrieval.
        """
        try:
            self.load_documents()
            
            if not self._vectorstore:
                return AgentResponse(
                    success=False,
                    content="",
                    error="No documents loaded in knowledge base"
                )
            
            # Retrieve relevant documents
            docs_with_scores = self._vectorstore.similarity_search_with_score(query, k=5)
            
            # Build context from retrieved documents
            if docs_with_scores:
                context_parts = []
                sources = []
                for doc, score in docs_with_scores:
                    source = doc.metadata.get("source", "unknown")
                    sources.append(source)
                    context_parts.append(f"[Source: {source}]\n{doc.page_content}")
                    
                context_text = "\n\n---\n\n".join(context_parts)
            else:
                context_text = "No relevant documents found in the knowledge base."
                sources = []
            
            # Build prompt with context
            messages = [
                {
                    "role": "system",
                    "content": f"""{self.get_system_prompt()}

Use the following context from the knowledge base to answer the question.
If the context doesn't contain relevant information, say so clearly.

CONTEXT:
{context_text}"""
                },
                {
                    "role": "user",
                    "content": query
                }
            ]
            
            # Get response from LLM
            result = self.chat(messages, use_tools=False)
            
            return AgentResponse(
                success=True,
                content=result["response"],
                metadata={
                    "sources": list(set(sources)),
                    "num_results": len(docs_with_scores)
                }
            )
            
        except Exception as e:
            logger.error(f"RAG Agent error: {e}")
            return AgentResponse(
                success=False,
                content="",
                error=str(e)
            )
    
    def get_system_prompt(self) -> str:
        return """You are a RAG (Retrieval Augmented Generation) Agent specialized in searching and retrieving information from a local knowledge base.

Your capabilities:
- Search through documents using semantic similarity
- Provide accurate answers based on retrieved context
- Cite sources when providing information

Guidelines:
- Always base your answers on the provided context
- If the context doesn't contain the answer, say "I couldn't find relevant information in the knowledge base"
- Cite the source documents when possible
- Be concise but thorough"""
