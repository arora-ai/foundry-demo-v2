"""
Base Agent class for all child agents
"""
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

import sys
sys.path.append('..')
from foundry_manager import FoundryLocalManager, get_foundry_manager

logger = logging.getLogger(__name__)

@dataclass
class AgentResponse:
    """Standard response from an agent"""
    success: bool
    content: str
    metadata: Dict[str, Any] = None
    error: str = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "content": self.content,
            "metadata": self.metadata or {},
            "error": self.error
        }


class BaseAgent(ABC):
    """
    Base class for all child agents in the multi-agent system.
    
    Each agent:
    - Has a specific capability/domain
    - Uses Foundry Local for LLM operations
    - Implements the execute() method for handling requests
    - Can define tools specific to its domain
    """
    
    def __init__(
        self,
        name: str,
        description: str,
        model: str,
        foundry_manager: Optional[FoundryLocalManager] = None
    ):
        """
        Initialize the base agent.
        
        Args:
            name: Agent name/identifier
            description: Description of agent capabilities
            model: Foundry Local model alias to use
            foundry_manager: Optional FoundryLocalManager instance
        """
        self.name = name
        self.description = description
        self.model = model
        self.foundry = foundry_manager or get_foundry_manager()
        self._tools: List[Dict[str, Any]] = []
        self._tool_executors: Dict[str, callable] = {}
        
        # Initialize agent-specific tools
        self._register_tools()
        
        logger.info(f"Initialized agent: {self.name}")
        
    @abstractmethod
    def _register_tools(self) -> None:
        """
        Register tools specific to this agent.
        Override in subclasses to add agent-specific tools.
        """
        pass
    
    @abstractmethod
    def execute(self, query: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Execute the agent's main task.
        
        Args:
            query: The user query or task
            context: Optional context from orchestrator
            
        Returns:
            AgentResponse with the result
        """
        pass
    
    def add_tool(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        executor: callable
    ) -> None:
        """
        Add a tool to this agent.
        
        Args:
            name: Tool name
            description: Tool description
            parameters: JSON schema for parameters
            executor: Function to execute when tool is called
        """
        tool_def = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters
            }
        }
        
        self._tools.append(tool_def)
        self._tool_executors[name] = executor
        
        logger.debug(f"Agent {self.name}: Registered tool '{name}'")
        
    def chat(
        self,
        messages: List[Dict[str, Any]],
        use_tools: bool = True,
        temperature: float = 0.7
    ) -> Dict[str, Any]:
        """
        Run a chat completion, optionally with tools.
        
        Args:
            messages: Chat messages
            use_tools: Whether to use registered tools
            temperature: Sampling temperature
            
        Returns:
            Response dict with content and metadata
        """
        if use_tools and self._tools:
            return self.foundry.chat_with_tools(
                messages=messages,
                model=self.model,
                tools=self._tools,
                tool_executors=self._tool_executors,
                temperature=temperature
            )
        else:
            response = self.foundry.chat_completion(
                messages=messages,
                model=self.model,
                temperature=temperature
            )
            return {
                "response": response.choices[0].message.content,
                "tool_calls": [],
                "iterations": 1
            }
            
    def get_system_prompt(self) -> str:
        """
        Get the system prompt for this agent.
        Override in subclasses for custom prompts.
        """
        return f"""You are {self.name}, a specialized AI agent.

Your capabilities: {self.description}

Guidelines:
- Focus on your specific domain of expertise
- Provide accurate and helpful responses
- If you can't help with something, say so clearly
- Use any available tools when needed"""

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name={self.name}, model={self.model})>"
