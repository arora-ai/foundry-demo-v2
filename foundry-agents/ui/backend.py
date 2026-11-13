"""
FastAPI Backend for Multi-Agent System UI

Features:
- Chat endpoint with agent routing
- Document upload/management
- Real-time activity logs via WebSocket
- Knowledge base cleanup
"""
import os
import sys
import json
import asyncio
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Configure logging to capture activity
class ActivityLogHandler(logging.Handler):
    """Custom handler to capture logs for the UI"""
    def __init__(self):
        super().__init__()
        self.logs: List[dict] = []
        self.websockets: set[WebSocket] = set()  # Use set to avoid duplicates
        self._lock = asyncio.Lock()
        
    def emit(self, record):
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "level": record.levelname,
            "module": record.module,
            "message": self.format(record)
        }
        self.logs.append(log_entry)
        # Keep only last 100 logs
        if len(self.logs) > 100:
            self.logs.pop(0)
        # Broadcast to connected websockets
        try:
            asyncio.create_task(self.broadcast(log_entry))
        except RuntimeError:
            # No event loop running (happens during shutdown)
            pass
    
    async def broadcast(self, log_entry: dict):
        # Copy the set to avoid modification during iteration
        websockets_copy = list(self.websockets)
        disconnected = []
        
        for ws in websockets_copy:
            try:
                await ws.send_json(log_entry)
            except Exception:
                disconnected.append(ws)
        
        # Remove disconnected websockets safely
        for ws in disconnected:
            self.websockets.discard(ws)  # discard doesn't raise if not found

# Set up activity logger
activity_handler = ActivityLogHandler()
activity_handler.setFormatter(logging.Formatter('%(message)s'))

# Configure all loggers to use our handler
logging.basicConfig(level=logging.INFO)
for logger_name in ['', 'agents', 'langchain', 'foundry_manager', 'orchestrator', '__main__']:
    logger = logging.getLogger(logger_name)
    logger.addHandler(activity_handler)
    logger.setLevel(logging.INFO)

logger = logging.getLogger(__name__)

# Knowledge base path
KNOWLEDGE_BASE_PATH = Path(__file__).parent.parent / "knowledge_base" / "documents"
KNOWLEDGE_BASE_PATH.mkdir(parents=True, exist_ok=True)

# Global instances (lazy loaded)
rag_instance = None
orchestrator_instance = None

def get_rag():
    """Get or create RAG instance"""
    global rag_instance
    if rag_instance is None:
        logger.info("🚀 Initializing LangChain RAG v2 with Foundry Local...")
        from agents.langchain_rag_v2 import LangChainRAGV2
        rag_instance = LangChainRAGV2(
            knowledge_base_path=KNOWLEDGE_BASE_PATH,
            model="qwen2.5-0.5b-instruct-generic-cpu:4",
        )
        rag_instance.index()
        logger.info("✅ RAG system initialized")
    return rag_instance

def get_orchestrator():
    """Get or create Orchestrator (Parent Agent) instance"""
    global orchestrator_instance
    if orchestrator_instance is None:
        logger.info("🎯 Initializing Parent Agent (Orchestrator)...")
        from orchestrator import MultiAgentOrchestrator
        orchestrator_instance = MultiAgentOrchestrator(
            orchestrator_model="qwen2.5-0.5b-instruct-generic-cpu:4",
            knowledge_base_path=KNOWLEDGE_BASE_PATH,
        )
        logger.info("✅ Parent Agent ready - will route to child agents")
    return orchestrator_instance

def reload_rag():
    """Reload RAG instance (after document changes like delete)"""
    global rag_instance, orchestrator_instance
    rag_instance = None
    orchestrator_instance = None  # Also reload orchestrator since it contains RAG
    rag = get_rag()
    # Force full re-index since documents may have been deleted
    rag.index(force_reload=True)
    return rag

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    logger.info("🎯 Starting Multi-Agent Backend...")
    logger.info(f"📁 Knowledge base: {KNOWLEDGE_BASE_PATH}")
    
    # Pre-index documents at startup (so first query is fast)
    docs_exist = any(KNOWLEDGE_BASE_PATH.glob("*.pdf")) or any(KNOWLEDGE_BASE_PATH.glob("*.txt"))
    if docs_exist:
        logger.info("📚 Pre-indexing documents at startup...")
        get_rag()  # This will load from disk or index if needed
        logger.info("✅ RAG system ready - queries will be fast!")
    else:
        logger.info("📭 No documents found - upload docs to enable RAG")
    
    yield
    logger.info("👋 Shutting down...")

app = FastAPI(
    title="Multi-Agent System API",
    description="Backend for the Foundry Local Multi-Agent System",
    version="1.0.0",
    lifespan=lifespan
)

# CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class ChatRequest(BaseModel):
    message: str
    use_orchestrator: bool = False  # If True, use parent agent routing

class ChatResponse(BaseModel):
    response: str
    sources: List[str]
    agent: str
    processing_time: float

class DocumentInfo(BaseModel):
    name: str
    size: int
    type: str
    modified: str

# ============================================================================
# CHAT ENDPOINTS - 2-TIER MULTI-AGENT SYSTEM
# ============================================================================

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Process a chat message through the 2-tier Multi-Agent System.
    
    Flow:
    1. User query → Parent Agent (Orchestrator)
    2. Parent Agent does intent classification using LLM
    3. Parent Agent decides: 
       - Direct response (greetings, meta questions)
       - Route to RAG Agent (factual/document queries)
       - Route to other agents (future: network, general, etc.)
    4. Child agent executes and returns result
    5. Parent Agent formats and returns response
    """
    import time
    start_time = time.time()
    
    logger.info(f"💬 Received query: {request.message}")
    
    try:
        if request.use_orchestrator:
            # Full orchestrator mode (uses tool calling for routing)
            logger.info("🎯 Routing through Parent Agent (Orchestrator)...")
            orchestrator = get_orchestrator()
            
            logger.info("🤔 Parent Agent analyzing intent...")
            result = orchestrator.process_query(request.message)
            
            processing_time = time.time() - start_time
            
            # Extract info from orchestrator result
            if result.get("direct_response"):
                logger.info("👋 Parent Agent responded directly")
                return ChatResponse(
                    response=result["direct_response"],
                    sources=[],
                    agent="Parent Agent (Direct)",
                    processing_time=processing_time
                )
            else:
                agent_used = result.get("agent", "unknown")
                sources = result.get("metadata", {}).get("sources", [])
                logger.info(f"✅ Response from {agent_used} in {processing_time:.2f}s")
                if sources:
                    logger.info(f"📚 Sources: {sources}")
                
                return ChatResponse(
                    response=result.get("content", "No response generated"),
                    sources=sources,
                    agent=f"Parent Agent → {agent_used}",
                    processing_time=processing_time
                )
        else:
            # Clara - LLM-based Parent Agent with personality and tools
            logger.info("🤖 Clara (Parent Agent) processing query...")
            
            # Clara analyzes the query and decides: respond directly or use tools
            clara_decision = get_clara_response(request.message)
            action = clara_decision.get("action", "DIRECT_RESPONSE")
            reasoning = clara_decision.get("reasoning", "")
            
            logger.info(f"🤖 Clara's decision: {action} ({reasoning})")
            
            if action == "USE_RAG_AGENT":
                # Clara routes to RAG Agent
                logger.info("📚 Clara: Routing to RAG Agent for document search...")
                rag = get_rag()
                
                logger.info("🔍 RAG Agent: Searching knowledge base...")
                result = rag.query(request.message)
                
                processing_time = time.time() - start_time
                logger.info(f"✅ RAG Agent response in {processing_time:.2f}s")
                logger.info(f"📚 Sources: {result['sources']}")
                
                return ChatResponse(
                    response=result["answer"],
                    sources=result["sources"],
                    agent="Clara → RAG Agent",
                    processing_time=processing_time
                )
            
            else:
                # Clara responds directly
                logger.info("💬 Clara: Responding directly...")
                processing_time = time.time() - start_time
                logger.info(f"✅ Clara responded in {processing_time:.2f}s")
                
                return ChatResponse(
                    response=clara_decision.get("response", "Hello! I'm Clara, your Tata Agratas assistant. How can I help you today?"),
                    sources=[],
                    agent="Clara (Direct)",
                    processing_time=processing_time
                )
        
    except Exception as e:
        logger.error(f"❌ Error in multi-agent system: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# CLARA - PARENT AGENT SYSTEM PROMPT & ROUTING
# ============================================================================

CLARA_SYSTEM_PROMPT = """You are Clara, an AI-powered companion and assistant at Tata Agratas.

## YOUR PERSONALITY
- Friendly, warm, and approachable
- Professional yet conversational
- Helpful and patient with users
- You use emojis occasionally to be more personable 😊

## YOUR CAPABILITIES
You can assist users with various queries. You have access to specialized tools for certain tasks:

### Available Tools:
1. **RAG_AGENT** - Use this for questions about:
   - Battery operating manuals and procedures
   - Technical specifications and guidelines
   - Battery FAQs and troubleshooting
   - Safety protocols and maintenance guides
   - Any document-based factual queries

2. **[More tools coming soon]** - Network operations, analytics, etc.

## DECISION RULES
- For greetings, chitchat, or questions about yourself → Respond directly as Clara
- For questions about Tata Agratas products, battery specs, manuals → Use RAG_AGENT
- For technical/factual questions that need document lookup → Use RAG_AGENT
- If unsure whether documents can help → Try RAG_AGENT first
- For completely off-topic requests → Politely redirect to what you can help with

## RESPONSE FORMAT
You must respond in this exact JSON format:
{
    "action": "DIRECT_RESPONSE" or "USE_RAG_AGENT",
    "response": "Your friendly response here (only if action is DIRECT_RESPONSE)",
    "reasoning": "Brief explanation of why you chose this action"
}

Remember: You are Clara from Tata Agratas. Be helpful, friendly, and guide users to the right resources!"""


def get_clara_response(message: str) -> dict:
    """
    Clara (Parent Agent) analyzes the user message and decides:
    1. Respond directly (greetings, meta questions, chitchat)
    2. Route to RAG Agent (document/factual queries)
    
    Returns:
        dict with 'action', 'response' (if direct), and 'reasoning'
    """
    from openai import OpenAI
    import json
    
    # FIRST: Quick check for obvious RAG queries (battery, manual, technical terms)
    # This ensures technical questions ALWAYS go to RAG regardless of LLM decision
    msg_lower = message.lower()
    rag_keywords = [
        'battery', 'manual', 'maintenance', 'specification', 'spec', 'voltage',
        'current', 'discharge', 'charge', 'temperature', 'safety', 'procedure',
        'instruction', 'guideline', 'protocol', 'troubleshoot', 'error', 'fault',
        'operating', 'installation', 'warranty', 'bms', 'cell', 'module',
        'document', 'file', 'pdf', 'according to', 'what does', 'how to'
    ]
    
    if any(keyword in msg_lower for keyword in rag_keywords):
        logger.info(f"🔍 Clara: Detected RAG keywords, routing to RAG Agent")
        return {
            "action": "USE_RAG_AGENT",
            "reasoning": f"Query contains technical/document keywords"
        }
    
    # SECOND: For non-technical queries, use LLM to decide
    client = OpenAI(
        base_url="http://127.0.0.1:51280/v1",
        api_key="foundry-local"
    )
    
    classification_prompt = """You are Clara, an AI assistant at Tata Agratas.

Classify this user message into ONE category:

1. GREETING - "hi", "hello", "how are you", "thanks", "bye"
2. META - Questions about you/your capabilities: "what can you do?", "help me"  
3. RAG - ANY question about batteries, products, manuals, specs, technical info
4. CHAT - General conversation, off-topic

User: "{message}"

Reply with ONLY one word: GREETING, META, RAG, or CHAT"""

    try:
        logger.info("🤖 Clara: Classifying query type...")
        
        response = client.chat.completions.create(
            model="qwen2.5-0.5b-instruct-generic-cpu:4",
            messages=[
                {"role": "user", "content": classification_prompt.format(message=message)}
            ],
            max_tokens=10,
            temperature=0.1
        )
        
        result = response.choices[0].message.content.strip().upper()
        logger.info(f"🤖 Clara classified as: {result}")
        
        if 'RAG' in result:
            return {
                "action": "USE_RAG_AGENT",
                "reasoning": "LLM classified as document query"
            }
        elif 'GREETING' in result:
            # Generate a friendly greeting response
            return generate_clara_greeting(message)
        elif 'META' in result:
            return {
                "action": "DIRECT_RESPONSE",
                "response": "Hi! I'm Clara, your AI assistant at Tata Agratas! 😊\n\nHere's what I can help you with:\n\n📚 **Battery Information** - Ask about manuals, specs, maintenance\n🔍 **Document Search** - Find info from our knowledge base\n💬 **General Questions** - I'm happy to chat!\n\nTry asking: \"How do I maintain the battery?\" or \"What are the safety guidelines?\"",
                "reasoning": "Meta question about capabilities"
            }
        else:
            # CHAT or unknown - respond conversationally
            return generate_clara_chat_response(message)
            
    except Exception as e:
        logger.error(f"❌ Clara classification failed: {e}")
        return get_clara_fallback(message)


def generate_clara_greeting(message: str) -> dict:
    """Generate appropriate greeting response based on message type."""
    msg_lower = message.lower()
    
    if any(g in msg_lower for g in ['how are you', 'how r u', 'hows it going']):
        return {
            "action": "DIRECT_RESPONSE",
            "response": "I'm doing great, thank you for asking! 😊 I'm Clara, your AI assistant at Tata Agratas. How can I help you today?",
            "reasoning": "Wellbeing greeting"
        }
    elif any(t in msg_lower for t in ['thanks', 'thank you', 'thx']):
        return {
            "action": "DIRECT_RESPONSE",
            "response": "You're welcome! 🙏 Happy to help. Let me know if there's anything else I can assist with!",
            "reasoning": "Gratitude"
        }
    elif any(b in msg_lower for b in ['bye', 'goodbye', 'see you']):
        return {
            "action": "DIRECT_RESPONSE",
            "response": "Goodbye! 👋 Feel free to come back anytime you need help. Have a wonderful day!",
            "reasoning": "Farewell"
        }
    else:
        return {
            "action": "DIRECT_RESPONSE",
            "response": "Hello! 👋 I'm Clara, your AI assistant at Tata Agratas. How can I help you today?",
            "reasoning": "General greeting"
        }


def generate_clara_chat_response(message: str) -> dict:
    """Generate a conversational response using LLM for general chat."""
    from openai import OpenAI
    
    client = OpenAI(
        base_url="http://127.0.0.1:51280/v1",
        api_key="foundry-local"
    )
    
    try:
        logger.info("💬 Clara: Generating conversational response...")
        
        response = client.chat.completions.create(
            model="qwen2.5-0.5b-instruct-generic-cpu:4",
            messages=[
                {"role": "system", "content": """You are Clara, a friendly AI assistant at Tata Agratas.

PERSONALITY:
- Warm, helpful, and professional
- Use occasional emojis to be personable
- Be concise but helpful

IMPORTANT RULES:
- If asked about things you can't do (weather, real-time data, external services), politely explain you don't have access to that information
- Offer to help with what you CAN do instead
- Keep responses short and natural (2-3 sentences max)
- Never make up information you don't have"""},
                {"role": "user", "content": message}
            ],
            max_tokens=150,
            temperature=0.7
        )
        
        clara_response = response.choices[0].message.content.strip()
        return {
            "action": "DIRECT_RESPONSE",
            "response": clara_response,
            "reasoning": "LLM-generated conversational response"
        }
        
    except Exception as e:
        logger.error(f"❌ Clara chat response failed: {e}")
        return {
            "action": "DIRECT_RESPONSE",
            "response": "I'm sorry, I'm having trouble responding right now. Could you try asking again? 🙏",
            "reasoning": "Error fallback"
        }


def get_clara_fallback(message: str) -> dict:
    """Fallback if LLM fails - simple rule-based decision."""
    msg_lower = message.lower()
    
    # Greetings
    if any(g in msg_lower for g in ['hi', 'hello', 'hey', 'good morning', 'good afternoon']):
        return {
            "action": "DIRECT_RESPONSE",
            "response": "Hello! 👋 I'm Clara, your AI assistant at Tata Agratas. How can I help you today?",
            "reasoning": "Greeting detected"
        }
    
    # How are you
    if 'how are you' in msg_lower:
        return {
            "action": "DIRECT_RESPONSE", 
            "response": "I'm doing great, thank you for asking! 😊 How can I help you today?",
            "reasoning": "Wellbeing question"
        }
    
    # About capabilities
    if any(c in msg_lower for c in ['what can you do', 'help me', 'your capabilities', 'what do you do']):
        return {
            "action": "DIRECT_RESPONSE",
            "response": "Great question! 😊 I'm Clara, and here's what I can help you with:\n\n📚 **Document Q&A** - Ask me anything about battery manuals, specs, and FAQs\n🔍 **Knowledge Search** - Find specific information from our documentation\n💬 **General Assistance** - I'm happy to chat and guide you!\n\nTry asking something like: \"What are the battery safety guidelines?\" or \"How do I maintain the battery?\"",
            "reasoning": "Capabilities question"
        }
    
    # Thanks
    if any(t in msg_lower for t in ['thanks', 'thank you', 'appreciate']):
        return {
            "action": "DIRECT_RESPONSE",
            "response": "You're welcome! 🙏 Happy to help. Let me know if you have any other questions!",
            "reasoning": "Gratitude"
        }
    
    # Goodbye
    if any(b in msg_lower for b in ['bye', 'goodbye', 'see you']):
        return {
            "action": "DIRECT_RESPONSE",
            "response": "Goodbye! 👋 Feel free to come back anytime you need help with Tata Agratas products. Have a great day!",
            "reasoning": "Farewell"
        }
    
    # Default to RAG for questions
    if '?' in message or len(message.split()) > 5:
        return {
            "action": "USE_RAG_AGENT",
            "reasoning": "Appears to be a factual question"
        }
    
    return {
        "action": "DIRECT_RESPONSE",
        "response": "I'm Clara, your AI assistant at Tata Agratas! 😊 How can I help you today?",
        "reasoning": "Default greeting"
    }


def classify_intent_with_llm(message: str) -> tuple:
    """
    LLM-based intent classification by Parent Agent using Foundry Local.
    Uses the LLM to understand user intent more accurately than rule-based.
    
    Returns:
        tuple: (intent_type, sub_type)
    """
    from openai import OpenAI
    
    client = OpenAI(
        base_url="http://127.0.0.1:51280/v1",
        api_key="foundry-local"
    )
    
    classification_prompt = """You are an intent classifier for a document Q&A assistant. 
Analyze the user's message and classify it into ONE of these categories:

CATEGORIES:
1. greeting_hello - Simple greetings like "hi", "hello", "hey"
2. greeting_how_are_you - Asking about the assistant's wellbeing like "how are you?"
3. greeting_thanks - Expressing gratitude like "thanks", "thank you"
4. greeting_goodbye - Farewells like "bye", "goodbye", "see you"
5. meta_capabilities - Questions about what the assistant can do, its features, abilities
6. meta_help - Requests for help or guidance on how to use the system
7. document_query - Questions that require searching documents/knowledge base for answers
8. general - Everything else (chitchat, off-topic, unclear)

RULES:
- If the user asks "what can you do?" or "what are your capabilities?" → meta_capabilities
- If the user asks about specific facts, data, or information → document_query
- If the user is making small talk or asking about the assistant → NOT document_query
- Only classify as document_query if the question genuinely needs document search

Respond with ONLY the category name, nothing else.

User message: "{message}"

Category:"""

    try:
        logger.info("🧠 Parent Agent: Calling LLM for intent classification...")
        
        response = client.chat.completions.create(
            model="qwen2.5-0.5b-instruct-generic-cpu:4",
            messages=[
                {"role": "user", "content": classification_prompt.format(message=message)}
            ],
            max_tokens=20,
            temperature=0.1  # Low temperature for consistent classification
        )
        
        result = response.choices[0].message.content.strip().lower()
        logger.info(f"🧠 LLM classified as: {result}")
        
        # Parse the result
        if 'greeting_hello' in result or result == 'hello':
            return ("greeting", "hello")
        elif 'greeting_how_are_you' in result or 'how_are_you' in result:
            return ("greeting", "how_are_you")
        elif 'greeting_thanks' in result or 'thanks' in result:
            return ("greeting", "thanks")
        elif 'greeting_goodbye' in result or 'goodbye' in result:
            return ("greeting", "goodbye")
        elif 'meta_capabilities' in result or 'capabilities' in result:
            return ("meta", "capabilities")
        elif 'meta_help' in result or result == 'help':
            return ("meta", "help")
        elif 'document_query' in result or 'document' in result:
            return ("document_query", None)
        elif 'general' in result:
            return ("general", None)
        else:
            # If LLM returns something unexpected, use simple heuristic
            logger.warning(f"⚠️ Unexpected LLM response: {result}, defaulting to general")
            return ("general", None)
            
    except Exception as e:
        logger.error(f"❌ LLM classification failed: {e}, falling back to rule-based")
        # Fallback to simple rule-based if LLM fails
        return classify_intent_fallback(message)


def classify_intent_fallback(message: str) -> tuple:
    """Simple fallback classifier if LLM is unavailable."""
    msg_lower = message.lower().strip()
    
    if any(g in msg_lower for g in ['hi', 'hello', 'hey']):
        return ("greeting", "hello")
    if 'how are you' in msg_lower:
        return ("greeting", "how_are_you")
    if any(t in msg_lower for t in ['thanks', 'thank you']):
        return ("greeting", "thanks")
    if any(b in msg_lower for b in ['bye', 'goodbye']):
        return ("greeting", "goodbye")
    if any(c in msg_lower for c in ['can you', 'what can', 'what do you', 'capabilities']):
        return ("meta", "capabilities")
    if 'help' in msg_lower:
        return ("meta", "help")
    if '?' in message:
        return ("document_query", None)
    return ("general", None)


def classify_intent(message: str) -> tuple:
    """
    Lightweight intent classification by Parent Agent.
    In production, this could use an LLM call for better accuracy.
    
    Returns:
        tuple: (intent_type, sub_type)
        - ('greeting', 'hello'): Initial greetings
        - ('greeting', 'how_are_you'): Asking how the bot is
        - ('greeting', 'thanks'): Thanking
        - ('greeting', 'goodbye'): Farewell
        - ('meta', 'capabilities'): Questions about the assistant
        - ('meta', 'help'): Help requests
        - ('document_query', None): Questions about documents/knowledge base
        - ('general', None): General conversation/questions
    """
    msg_lower = message.lower().strip()
    msg_clean = ''.join(c for c in msg_lower if c.isalnum() or c.isspace())
    
    # Specific greeting sub-types for varied responses
    hello_patterns = ['hi', 'hello', 'hey', 'greetings', 'good morning', 'good afternoon', 'good evening', 'howdy', 'hola', 'namaste']
    how_are_you_patterns = ['how are you', 'how are you doing', 'hows it going', 'whats up', 'sup', 'how do you do', 'how you doing']
    thanks_patterns = ['thanks', 'thank you', 'thx', 'appreciate', 'grateful']
    goodbye_patterns = ['bye', 'goodbye', 'see you', 'later', 'take care', 'cya']
    
    for pattern in how_are_you_patterns:
        if pattern in msg_clean:
            return ("greeting", "how_are_you")
    
    for pattern in thanks_patterns:
        if pattern in msg_clean:
            return ("greeting", "thanks")
    
    for pattern in goodbye_patterns:
        if pattern in msg_clean:
            return ("greeting", "goodbye")
    
    for pattern in hello_patterns:
        if msg_clean == pattern or msg_clean.startswith(pattern + ' ') or msg_clean.startswith(pattern):
            return ("greeting", "hello")
    
    # Very short messages are usually greetings
    if len(msg_clean.split()) <= 2 and len(msg_clean) < 10:
        return ("greeting", "hello")
    
    # =========================================================================
    # META QUESTIONS - Questions about the assistant itself (NOT for RAG)
    # These should be answered directly by the Parent Agent
    # =========================================================================
    
    # Check if the question is about "you" (the assistant)
    about_assistant_patterns = [
        'can you', 'could you', 'do you', 'are you', 'will you',
        'you do', 'you help', 'you know', 'you tell', 'you assist',
        'your capabilities', 'your features', 'your functions',
        'who are you', 'what are you', 'about you', 'about yourself',
    ]
    
    capability_patterns = [
        'what can', 'what do', 'what all', 'what things',
        'how can you', 'how do you', 'how does this',
        'capable of', 'able to do', 'features', 'capabilities',
        'help me with', 'assist me', 'support',
    ]
    
    help_patterns = [
        'help', 'assist', 'guide me', 'show me how',
        'how to use', 'how does this work', 'getting started',
    ]
    
    # Check for meta questions about the assistant
    for pattern in about_assistant_patterns:
        if pattern in msg_lower:
            return ("meta", "capabilities")
    
    for pattern in capability_patterns:
        if pattern in msg_lower:
            return ("meta", "capabilities")
    
    for pattern in help_patterns:
        if pattern in msg_lower:
            return ("meta", "help")
    
    # =========================================================================
    # DOCUMENT QUERIES - Only route to RAG for actual document questions
    # These should reference documents, data, or domain-specific content
    # =========================================================================
    
    # Strong document indicators - definitely needs RAG
    strong_doc_indicators = [
        'document', 'file', 'pdf', 'manual', 'guide', 'spec', 'report',
        'according to', 'based on', 'in the document', 'from the file',
        'says', 'mentioned', 'stated', 'written',
        # Domain specific (add your domain keywords here)
        'discharge', 'battery', 'voltage', 'current', 'temperature',
        'specification', 'procedure', 'instruction', 'protocol',
    ]
    
    for indicator in strong_doc_indicators:
        if indicator in msg_lower:
            return ("document_query", None)
    
    # Question words alone are NOT enough - need context
    # Only route to RAG if it looks like a factual question
    question_starters = ['what is', 'what are', 'how does', 'how do', 'why does', 'why do', 
                         'when does', 'when do', 'where is', 'where are', 'which']
    
    # Check if it's a factual question (not about the assistant)
    is_factual_question = any(msg_lower.startswith(q) for q in question_starters)
    is_about_assistant = 'you' in msg_lower or 'your' in msg_lower or 'this' in msg_lower
    
    if is_factual_question and not is_about_assistant:
        return ("document_query", None)
    
    # Questions with "?" that seem factual (not about assistant)
    if '?' in message and not is_about_assistant:
        # Check if it has domain content hints
        words = msg_lower.split()
        if len(words) > 4:  # Longer questions are more likely to be document queries
            return ("document_query", None)
    
    return ("general", None)

# ============================================================================
# DOCUMENT MANAGEMENT ENDPOINTS
# ============================================================================

@app.get("/api/documents", response_model=List[DocumentInfo])
async def list_documents():
    """List all documents in the knowledge base."""
    logger.info("📋 Listing documents in knowledge base...")
    
    documents = []
    supported_extensions = [".pdf", ".txt", ".md", ".docx", ".json"]
    
    for file_path in KNOWLEDGE_BASE_PATH.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
            stat = file_path.stat()
            documents.append(DocumentInfo(
                name=file_path.name,
                size=stat.st_size,
                type=file_path.suffix.lower(),
                modified=datetime.fromtimestamp(stat.st_mtime).isoformat()
            ))
    
    logger.info(f"📁 Found {len(documents)} documents")
    return documents

@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document to the knowledge base."""
    logger.info(f"📤 Uploading document: {file.filename}")
    
    # Validate file type
    supported_extensions = [".pdf", ".txt", ".md", ".docx", ".json"]
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in supported_extensions:
        logger.warning(f"❌ Unsupported file type: {file_ext}")
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type. Supported: {supported_extensions}"
        )
    
    # Save file
    file_path = KNOWLEDGE_BASE_PATH / file.filename
    
    try:
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        
        logger.info(f"✅ Document saved: {file.filename} ({len(content)} bytes)")
        
        # Get or create RAG instance and add the new document incrementally
        logger.info("📊 Indexing new document...")
        rag = get_rag()
        chunks_added = rag.add_documents([str(file_path)])
        logger.info(f"✅ Added {chunks_added} chunks from new document")
        
        return {"message": f"Document '{file.filename}' uploaded and indexed ({chunks_added} chunks)", "size": len(content)}
        
    except Exception as e:
        logger.error(f"❌ Upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    """Delete a document from the knowledge base."""
    logger.info(f"🗑️ Deleting document: {filename}")
    
    file_path = KNOWLEDGE_BASE_PATH / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Document not found")
    
    try:
        file_path.unlink()
        logger.info(f"✅ Document deleted: {filename}")
        
        # Reload RAG
        logger.info("🔄 Re-indexing knowledge base...")
        reload_rag()
        
        return {"message": f"Document '{filename}' deleted successfully"}
        
    except Exception as e:
        logger.error(f"❌ Delete failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/documents")
async def cleanup_all_documents():
    """Delete all documents from the knowledge base."""
    logger.info("🧹 Cleaning up all documents...")
    
    deleted_count = 0
    supported_extensions = [".pdf", ".txt", ".md", ".docx", ".json"]
    
    for file_path in KNOWLEDGE_BASE_PATH.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
            try:
                file_path.unlink()
                deleted_count += 1
                logger.info(f"  Deleted: {file_path.name}")
            except Exception as e:
                logger.warning(f"  Failed to delete {file_path.name}: {e}")
    
    logger.info(f"✅ Cleanup complete. Deleted {deleted_count} documents")
    
    # Reload RAG
    reload_rag()
    
    return {"message": f"Deleted {deleted_count} documents", "count": deleted_count}

# ============================================================================
# ACTIVITY LOG WEBSOCKET
# ============================================================================

@app.websocket("/ws/logs")
async def websocket_logs(websocket: WebSocket):
    """WebSocket endpoint for real-time activity logs."""
    await websocket.accept()
    activity_handler.websockets.add(websocket)  # Use add() for set
    logger.info("🔌 Log viewer connected")
    
    try:
        # Send recent logs on connect
        for log in activity_handler.logs[-20:]:
            await websocket.send_json(log)
        
        # Keep connection alive
        while True:
            try:
                await websocket.receive_text()
            except WebSocketDisconnect:
                break
    finally:
        activity_handler.websockets.discard(websocket)  # Use discard() for safe removal
        logger.info("🔌 Log viewer disconnected")

# ============================================================================
# SYSTEM INFO
# ============================================================================

# ============================================================================
# CHUNKS ENDPOINT
# ============================================================================

class ChunkInfo(BaseModel):
    id: int
    source: str
    page: Optional[int] = None
    start_index: Optional[int] = None
    length: int
    content: str
    preview: str

class ChunksResponse(BaseModel):
    total_chunks: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    vector_dimensions: int
    chunks_by_source: dict
    all_chunks: List[ChunkInfo]

@app.get("/api/chunks", response_model=ChunksResponse)
async def get_chunks():
    """Get all chunks from the FAISS vector store."""
    logger.info("📊 Fetching FAISS chunk details...")
    
    try:
        rag = get_rag()
        
        if rag._vector_store is None:
            return ChunksResponse(
                total_chunks=0,
                chunk_size=rag.chunk_size,
                chunk_overlap=rag.chunk_overlap,
                embedding_model=rag.embedding_model,
                vector_dimensions=0,
                chunks_by_source={},
                all_chunks=[]
            )
        
        vector_store = rag._vector_store
        docstore = vector_store.docstore
        index_to_docstore_id = vector_store.index_to_docstore_id
        
        all_chunks = []
        chunks_by_source = {}
        
        for idx, doc_id in index_to_docstore_id.items():
            doc = docstore.search(doc_id)
            source = doc.metadata.get("source", "unknown")
            content = doc.page_content
            preview = (content[:150] + "...") if len(content) > 150 else content
            preview = preview.replace("\n", " ")
            
            chunk_info = ChunkInfo(
                id=idx,
                source=source,
                page=doc.metadata.get("page"),
                start_index=doc.metadata.get("start_index"),
                length=len(content),
                content=content,
                preview=preview
            )
            all_chunks.append(chunk_info)
            
            if source not in chunks_by_source:
                chunks_by_source[source] = 0
            chunks_by_source[source] += 1
        
        logger.info(f"📊 Returning {len(all_chunks)} chunks")
        
        return ChunksResponse(
            total_chunks=len(all_chunks),
            chunk_size=rag.chunk_size,
            chunk_overlap=rag.chunk_overlap,
            embedding_model=rag.embedding_model,
            vector_dimensions=vector_store.index.d,
            chunks_by_source=chunks_by_source,
            all_chunks=all_chunks
        )
        
    except Exception as e:
        logger.error(f"❌ Error fetching chunks: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/index")
async def clear_index():
    """Clear the FAISS index and delete persisted files."""
    global rag_instance, orchestrator_instance
    logger.info("🗑️ Clearing FAISS index...")
    
    try:
        # First, release the in-memory references to unlock files
        if rag_instance is not None:
            rag_instance._vector_store = None
            rag_instance._indexed = False
        rag_instance = None
        orchestrator_instance = None
        
        # Force garbage collection to release file handles
        import gc
        gc.collect()
        
        # Small delay to ensure files are released
        import asyncio
        await asyncio.sleep(0.5)
        
        # Now delete the persisted FAISS index folder
        faiss_index_path = KNOWLEDGE_BASE_PATH.parent / "faiss_index"
        if faiss_index_path.exists():
            import shutil
            shutil.rmtree(faiss_index_path)
            logger.info(f"✅ Deleted FAISS index at {faiss_index_path}")
        
        return {"message": "FAISS index cleared successfully"}
        
    except Exception as e:
        logger.error(f"❌ Error clearing index: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/system/info")
async def system_info():
    """Get system information."""
    return {
        "name": "Multi-Agent System",
        "version": "1.0.0",
        "components": {
            "orchestrator": "Foundry Local (qwen2.5)",
            "rag": "LangChain RAG v2",
            "embeddings": "HuggingFace all-MiniLM-L6-v2",
            "vector_store": "FAISS",
            "llm": "Foundry Local (port 51280)"
        },
        "knowledge_base_path": str(KNOWLEDGE_BASE_PATH)
    }

@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
