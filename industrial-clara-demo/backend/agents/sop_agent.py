"""
Industrial CLARA v1.0 – SOP Knowledge Agent
Retrieves and presents SOP/process documentation in structured step format.
Runs entirely on Foundry Local (edge, airgapped).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import RAG_CONFIG, FAISS_INDEX_DIR, KNOWLEDGE_BASE_DIR
from agents.text_utils import collapse_repetition
from llm_factory import make_llm

logger = logging.getLogger(__name__)


class SOPAgent:
    """
    RAG-powered SOP retrieval agent.

    Pipeline:
      Load docs → chunk → embed (local) → FAISS → retrieve → LLM answer
    """

    def __init__(
        self,
        knowledge_path: Optional[Path] = None,
        index_path: Optional[Path] = None,
    ):
        self.knowledge_path = knowledge_path or KNOWLEDGE_BASE_DIR
        self.index_path = index_path or FAISS_INDEX_DIR
        self._vector_store = None
        self._llm = None
        self._embeddings = None
        self._indexed = False

        # Force offline mode for airgapped deployment
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # ------------------------------------------------------------------
    # Lazy-init helpers
    # ------------------------------------------------------------------

    def _get_embeddings(self):
        if self._embeddings is None:
            from sentence_transformers import SentenceTransformer
            from langchain_community.embeddings import HuggingFaceEmbeddings

            model_name = RAG_CONFIG["embedding_model"]
            self._embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            logger.info(f"Loaded embedding model: {model_name}")
        return self._embeddings

    def _get_llm(self):
        if self._llm is None:
            self._llm = make_llm(
                "sop_agent",
                temperature=0.3,       # Low temp for factual SOP answers
                max_tokens=384,        # Concise procedures; bounds worst-case latency
                timeout=180,
                # frequency_penalty strongly discourages the verbatim repetition loops
                # a small edge model is prone to (e.g. "Step 8…46: conduct regular audits…").
                model_kwargs={"frequency_penalty": 0.6, "presence_penalty": 0.3},
            )
        return self._llm

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def _load_documents(self) -> list:
        from langchain_community.document_loaders import PyPDFLoader, TextLoader

        docs: list = []
        for p in sorted(self.knowledge_path.rglob("*")):
            if p.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(p))
            elif p.suffix.lower() in (".txt", ".md"):
                loader = TextLoader(str(p), encoding="utf-8")
            else:
                continue
            loaded = loader.load()
            for d in loaded:
                d.metadata["source"] = p.name
            docs.extend(loaded)

        logger.info(f"Loaded {len(docs)} document pages from {self.knowledge_path}")
        return docs

    def _split(self, docs: list) -> list:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=RAG_CONFIG["chunk_size"],
            chunk_overlap=RAG_CONFIG["chunk_overlap"],
            add_start_index=True,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(docs)
        logger.info(f"Split into {len(chunks)} chunks")
        return chunks

    def index(self, force: bool = False) -> int:
        """Build or load the FAISS index. Returns chunk count."""
        if self._indexed and not force:
            return 0

        from langchain_community.vectorstores import FAISS

        saved = self.index_path / "index.faiss"
        if not force and saved.exists():
            self._vector_store = FAISS.load_local(
                str(self.index_path),
                self._get_embeddings(),
                allow_dangerous_deserialization=True,
            )
            self._indexed = True
            logger.info("Loaded cached FAISS index")
            return 0

        docs = self._load_documents()
        if not docs:
            logger.warning("No SOP documents found to index")
            return 0

        chunks = self._split(docs)
        self._vector_store = FAISS.from_documents(chunks, self._get_embeddings())
        self._vector_store.save_local(str(self.index_path))
        self._indexed = True
        logger.info(f"Created FAISS index with {len(chunks)} vectors")
        return len(chunks)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, question: str) -> Dict[str, Any]:
        """
        Search SOPs and return a structured answer with sources.
        """
        self.index()

        if not self._vector_store:
            return {"answer": "No SOP documents have been indexed yet.", "sources": [], "chunks": []}

        results = self._vector_store.similarity_search_with_score(question, k=RAG_CONFIG["top_k"])

        context_parts: List[str] = []
        sources: List[str] = []
        chunks: List[Dict[str, Any]] = []

        for doc, score in results:
            src = doc.metadata.get("source", "unknown")
            context_parts.append(f"[Source: {src}]\n{doc.page_content}")
            if src not in sources:
                sources.append(src)
            chunks.append({
                "content": doc.page_content[:300],
                "source": src,
                "score": round(float(score), 4),
            })

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = (
            "You are Industrial CLARA, an AI SOP Knowledge Navigator for a battery manufacturing gigafactory.\n"
            "Your role is to provide accurate, step-by-step SOP guidance to shopfloor operators.\n\n"
            "RULES:\n"
            "1. ONLY use information from the provided SOP documents. Never invent steps.\n"
            "2. Structure answers as numbered steps/checklists when describing procedures.\n"
            "3. Always cite the source SOP document name.\n"
            "4. If the answer is not in the documents, say: 'This information is not available in the current SOP library.'\n"
            "5. Keep language clear, concise, and suitable for shopfloor use.\n"
            "6. For safety-critical steps, prefix with ⚠️ WARNING.\n"
            "7. Output ONLY the numbered procedure steps. Do NOT add an introduction, "
            "summary, or any commentary before or after the steps.\n"
            "8. Each step must be distinct. Never repeat a step or restate it with a "
            "different number. Stop as soon as the procedure is complete.\n"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"SOP Context:\n{context}\n\nOperator Question: {question}"},
        ]

        llm = self._get_llm()
        try:
            content = llm.invoke(messages).content or ""
        except Exception as e:  # transient Foundry Local blip -> degrade gracefully
            logger.warning(f"SOP LLM call failed ({type(e).__name__}: {e})")
            doc = sources[0] if sources else "the SOP library"
            return {
                "answer": (
                    f"⚠️ I couldn't reach the local AI service to summarise the SOP. "
                    f"The relevant document is **{doc}** — please retry in a moment."
                ),
                "sources": sources,
                "chunks": chunks,
            }

        return {
            "answer": collapse_repetition(content),
            "sources": sources,
            "chunks": chunks,
        }
