"""
RAG Agent - Local knowledge base search and retrieval
"""
import logging
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

from .base_agent import BaseAgent, AgentResponse

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents a document chunk"""
    content: str
    source: str
    chunk_id: int
    metadata: Dict[str, Any] = None


class SimpleVectorStore:
    """
    Simple in-memory vector store using sentence-transformers.
    For production, use FAISS, ChromaDB, or similar.
    """
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.embedding_model = embedding_model
        self.documents: List[Document] = []
        self.embeddings: List[List[float]] = []
        self._encoder = None
        
    def _get_encoder(self):
        """Lazy load the sentence transformer model"""
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._encoder = SentenceTransformer(self.embedding_model)
                logger.info(f"Loaded embedding model: {self.embedding_model}")
            except ImportError:
                logger.warning("sentence-transformers not installed. Using fallback.")
                self._encoder = "fallback"
        return self._encoder
    
    def _compute_embedding(self, text: str) -> List[float]:
        """Compute embedding for text"""
        encoder = self._get_encoder()
        if encoder == "fallback":
            # Simple fallback: use hash-based pseudo-embedding
            import hashlib
            hash_val = hashlib.md5(text.encode()).hexdigest()
            return [int(hash_val[i:i+2], 16) / 255.0 for i in range(0, 32, 2)]
        return encoder.encode(text).tolist()
    
    def add_document(self, doc: Document) -> None:
        """Add a document to the store"""
        embedding = self._compute_embedding(doc.content)
        self.documents.append(doc)
        self.embeddings.append(embedding)
        
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        if not self.documents:
            return []
            
        query_embedding = self._compute_embedding(query)
        
        # Compute cosine similarities
        scores = []
        for i, doc_embedding in enumerate(self.embeddings):
            score = self._cosine_similarity(query_embedding, doc_embedding)
            scores.append((i, score))
        
        # Sort by score descending
        scores.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for idx, score in scores[:top_k]:
            doc = self.documents[idx]
            results.append({
                "content": doc.content,
                "source": doc.source,
                "score": score,
                "metadata": doc.metadata
            })
            
        return results
    
    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors"""
        import math
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)


class RAGAgent(BaseAgent):
    """
    RAG (Retrieval Augmented Generation) Agent
    
    Capabilities:
    - Document ingestion from various formats
    - Vector-based semantic search
    - Context-aware answer generation
    """
    
    def __init__(
        self,
        name: str = "RAG Agent",
        description: str = "Search and retrieve information from local documents",
        model: str = "phi-3-mini-4k",
        knowledge_base_path: Optional[Path] = None,
        **kwargs
    ):
        self.knowledge_base_path = knowledge_base_path or Path("knowledge_base/documents")
        self.vector_store = SimpleVectorStore()
        self._documents_loaded = False
        
        super().__init__(name=name, description=description, model=model, **kwargs)
        
    def _register_tools(self) -> None:
        """Register RAG-specific tools"""
        
        # Tool: Search documents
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
        
        # Tool: List documents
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
        
        # Tool: Get document content
        self.add_tool(
            name="get_document",
            description="Get the full content of a specific document",
            parameters={
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The filename of the document to retrieve"
                    }
                },
                "required": ["filename"]
            },
            executor=self._get_document
        )
        
    def load_documents(self, force_reload: bool = False) -> int:
        """
        Load documents from the knowledge base directory.
        
        Args:
            force_reload: Force reload even if already loaded
            
        Returns:
            Number of document chunks loaded
        """
        if self._documents_loaded and not force_reload:
            return len(self.vector_store.documents)
            
        self.vector_store = SimpleVectorStore()  # Reset
        
        if not self.knowledge_base_path.exists():
            logger.warning(f"Knowledge base path does not exist: {self.knowledge_base_path}")
            return 0
            
        chunk_count = 0
        supported_extensions = [".txt", ".md", ".json", ".pdf", ".docx"]
        
        for file_path in self.knowledge_base_path.rglob("*"):
            if file_path.suffix.lower() not in supported_extensions:
                continue
                
            try:
                # Load content based on file type
                content = self._load_file_content(file_path)
                if not content:
                    continue
                    
                chunks = self._chunk_text(content)
                
                for i, chunk in enumerate(chunks):
                    doc = Document(
                        content=chunk,
                        source=str(file_path.name),
                        chunk_id=i,
                        metadata={"file_path": str(file_path)}
                    )
                    self.vector_store.add_document(doc)
                    chunk_count += 1
                    
                logger.info(f"Loaded {len(chunks)} chunks from {file_path.name}")
                
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
                
        self._documents_loaded = True
        logger.info(f"Total documents loaded: {chunk_count} chunks")
        return chunk_count
    
    def _load_file_content(self, file_path: Path) -> str:
        """
        Load content from various file types.
        
        Supports: .txt, .md, .json, .pdf, .docx
        """
        suffix = file_path.suffix.lower()
        
        try:
            if suffix in [".txt", ".md"]:
                return file_path.read_text(encoding="utf-8")
                
            elif suffix == ".json":
                import json
                data = json.loads(file_path.read_text(encoding="utf-8"))
                # Convert JSON to readable text
                return json.dumps(data, indent=2)
                
            elif suffix == ".pdf":
                return self._load_pdf(file_path)
                
            elif suffix == ".docx":
                return self._load_docx(file_path)
                
            else:
                logger.warning(f"Unsupported file type: {suffix}")
                return ""
                
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return ""
    
    def _load_pdf(self, file_path: Path) -> str:
        """Load text content from a PDF file"""
        try:
            from pypdf import PdfReader
            
            reader = PdfReader(str(file_path))
            text_parts = []
            
            for page_num, page in enumerate(reader.pages, 1):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(f"[Page {page_num}]\n{page_text}")
            
            content = "\n\n".join(text_parts)
            logger.info(f"Loaded PDF: {file_path.name} ({len(reader.pages)} pages)")
            return content
            
        except ImportError:
            logger.error("pypdf not installed. Install with: pip install pypdf")
            return ""
        except Exception as e:
            logger.error(f"Error reading PDF {file_path}: {e}")
            return ""
    
    def _load_docx(self, file_path: Path) -> str:
        """Load text content from a Word document"""
        try:
            from docx import Document as DocxDocument
            
            doc = DocxDocument(str(file_path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            
            content = "\n\n".join(paragraphs)
            logger.info(f"Loaded DOCX: {file_path.name} ({len(paragraphs)} paragraphs)")
            return content
            
        except ImportError:
            logger.error("python-docx not installed. Install with: pip install python-docx")
            return ""
        except Exception as e:
            logger.error(f"Error reading DOCX {file_path}: {e}")
            return ""
        
    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks"""
        if len(text) <= chunk_size:
            return [text]
            
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            
            # Try to break at sentence boundary
            if end < len(text):
                last_period = chunk.rfind('.')
                last_newline = chunk.rfind('\n')
                break_point = max(last_period, last_newline)
                if break_point > chunk_size // 2:
                    chunk = chunk[:break_point + 1]
                    end = start + break_point + 1
                    
            chunks.append(chunk.strip())
            start = end - overlap
            
        return chunks
        
    def _search_documents(self, query: str, top_k: int = 5) -> str:
        """Tool: Search documents in the knowledge base"""
        self.load_documents()
        
        results = self.vector_store.search(query, top_k=top_k)
        
        if not results:
            return json.dumps({"status": "no_results", "message": "No relevant documents found"})
            
        return json.dumps({
            "status": "success",
            "query": query,
            "results": results
        }, indent=2)
        
    def _list_documents(self) -> str:
        """Tool: List all available documents"""
        if not self.knowledge_base_path.exists():
            return json.dumps({"status": "error", "message": "Knowledge base path not found"})
            
        files = []
        for file_path in self.knowledge_base_path.rglob("*"):
            if file_path.is_file():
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
        
    def _get_document(self, filename: str) -> str:
        """Tool: Get full content of a document"""
        file_path = self.knowledge_base_path / filename
        
        if not file_path.exists():
            # Try finding by partial match
            for fp in self.knowledge_base_path.rglob(f"*{filename}*"):
                file_path = fp
                break
                
        if not file_path.exists():
            return json.dumps({"status": "error", "message": f"Document not found: {filename}"})
            
        try:
            content = file_path.read_text(encoding="utf-8")
            return json.dumps({
                "status": "success",
                "filename": filename,
                "content": content[:5000]  # Limit content size
            })
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)})
            
    def execute(self, query: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Execute a RAG query.
        
        Args:
            query: User's question
            context: Optional context from orchestrator
            
        Returns:
            AgentResponse with the answer
        """
        try:
            # Ensure documents are loaded
            self.load_documents()
            
            # Search for relevant context
            search_results = self.vector_store.search(query, top_k=5)
            
            # Build context from search results
            if search_results:
                context_text = "\n\n".join([
                    f"[Source: {r['source']}]\n{r['content']}"
                    for r in search_results
                ])
            else:
                context_text = "No relevant documents found in the knowledge base."
                
            # Build messages for the LLM
            messages = [
                {
                    "role": "system",
                    "content": f"""{self.get_system_prompt()}

You have access to a local knowledge base. Use the provided context to answer questions.
If the context doesn't contain relevant information, say so clearly.

CONTEXT FROM KNOWLEDGE BASE:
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
                    "sources": [r["source"] for r in search_results],
                    "num_results": len(search_results)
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
