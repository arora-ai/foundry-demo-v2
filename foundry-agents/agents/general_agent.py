"""
General Agent - General conversation and analysis
"""
import logging
from typing import Dict, Any, List, Optional

from .base_agent import BaseAgent, AgentResponse

logger = logging.getLogger(__name__)


class GeneralAgent(BaseAgent):
    """
    General Agent for conversation, analysis, and reasoning tasks.
    
    Capabilities:
    - General Q&A
    - Text summarization
    - Analysis and reasoning
    - Conversation
    """
    
    def __init__(
        self,
        name: str = "General Agent",
        description: str = "General conversation, analysis, and reasoning",
        model: str = "phi-3-mini-4k",
        **kwargs
    ):
        super().__init__(name=name, description=description, model=model, **kwargs)
        
    def _register_tools(self) -> None:
        """Register general tools"""
        
        # Tool: Summarize text
        self.add_tool(
            name="summarize",
            description="Summarize a piece of text",
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to summarize"
                    },
                    "max_length": {
                        "type": "integer",
                        "description": "Maximum length of summary in words",
                        "default": 100
                    }
                },
                "required": ["text"]
            },
            executor=self._summarize_text
        )
        
        # Tool: Analyze sentiment
        self.add_tool(
            name="analyze_sentiment",
            description="Analyze the sentiment of a text",
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to analyze"
                    }
                },
                "required": ["text"]
            },
            executor=self._analyze_sentiment
        )
        
        # Tool: Extract key points
        self.add_tool(
            name="extract_key_points",
            description="Extract key points from a text",
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to extract key points from"
                    },
                    "num_points": {
                        "type": "integer",
                        "description": "Number of key points to extract",
                        "default": 5
                    }
                },
                "required": ["text"]
            },
            executor=self._extract_key_points
        )
        
    def _summarize_text(self, text: str, max_length: int = 100) -> str:
        """Tool: Summarize text using the LLM"""
        # This will be handled by the LLM in the main chat
        return f"[Summarization requested for {len(text)} characters, max {max_length} words]"
        
    def _analyze_sentiment(self, text: str) -> str:
        """Tool: Analyze sentiment"""
        # Simple keyword-based sentiment as fallback
        positive_words = ["good", "great", "excellent", "happy", "love", "wonderful", "amazing"]
        negative_words = ["bad", "terrible", "awful", "sad", "hate", "horrible", "poor"]
        
        text_lower = text.lower()
        pos_count = sum(1 for word in positive_words if word in text_lower)
        neg_count = sum(1 for word in negative_words if word in text_lower)
        
        if pos_count > neg_count:
            sentiment = "positive"
        elif neg_count > pos_count:
            sentiment = "negative"
        else:
            sentiment = "neutral"
            
        return f"Sentiment: {sentiment} (positive indicators: {pos_count}, negative indicators: {neg_count})"
        
    def _extract_key_points(self, text: str, num_points: int = 5) -> str:
        """Tool: Extract key points"""
        # Simple extraction based on sentences
        sentences = [s.strip() for s in text.replace('\n', '. ').split('.') if s.strip()]
        key_sentences = sentences[:num_points]
        
        return "Key points:\n" + "\n".join(f"- {s}" for s in key_sentences)
        
    def execute(self, query: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Execute a general query.
        
        Args:
            query: User's question or request
            context: Optional context from orchestrator
            
        Returns:
            AgentResponse with the answer
        """
        try:
            # Build context from any provided information
            context_text = ""
            if context:
                if context.get("previous_responses"):
                    context_text = "\n\nContext from previous interactions:\n"
                    for resp in context["previous_responses"]:
                        context_text += f"- {resp}\n"
                        
            # Build messages
            system_prompt = self.get_system_prompt()
            if context_text:
                system_prompt += context_text
                
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ]
            
            # Get response
            result = self.chat(messages, use_tools=False)
            
            return AgentResponse(
                success=True,
                content=result["response"],
                metadata={"iterations": result.get("iterations", 1)}
            )
            
        except Exception as e:
            logger.error(f"General Agent error: {e}")
            return AgentResponse(
                success=False,
                content="",
                error=str(e)
            )
            
    def get_system_prompt(self) -> str:
        return """You are a helpful General Agent capable of conversation, analysis, and reasoning.

Your capabilities:
- Answer general questions
- Provide explanations and analysis
- Summarize information
- Help with reasoning and problem-solving

Guidelines:
- Be helpful and informative
- Provide clear, well-structured responses
- If you don't know something, say so
- Ask for clarification if the question is unclear"""
