"""
Foundry Local Manager - Wrapper for managing Foundry Local service and models
"""
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from openai import OpenAI

logger = logging.getLogger(__name__)

@dataclass
class ModelInfo:
    """Information about a loaded model"""
    id: str
    alias: str
    status: str
    endpoint: str

class FoundryLocalManager:
    """
    Manages Foundry Local service and model interactions.
    
    This wrapper provides:
    - Model initialization and management
    - OpenAI-compatible client creation
    - Tool-calling support for capable models
    """
    
    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:51280/v1",
        api_key: str = ""  # Foundry Local doesn't require API key
    ):
        """
        Initialize the Foundry Local Manager.
        
        Args:
            endpoint: Foundry Local service endpoint
            api_key: API key (optional for local usage)
        """
        self.endpoint = endpoint
        self.api_key = api_key
        self._loaded_models: Dict[str, ModelInfo] = {}
        self._clients: Dict[str, OpenAI] = {}
        
    def get_client(self, model_alias: Optional[str] = None) -> OpenAI:
        """
        Get an OpenAI-compatible client for Foundry Local.
        
        Args:
            model_alias: Optional model alias for the client
            
        Returns:
            OpenAI client configured for Foundry Local
        """
        cache_key = model_alias or "default"
        
        if cache_key not in self._clients:
            self._clients[cache_key] = OpenAI(
                base_url=self.endpoint,
                api_key=self.api_key if self.api_key else "not-needed"
            )
            
        return self._clients[cache_key]
    
    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stream: bool = False
    ) -> Any:
        """
        Create a chat completion using Foundry Local.
        
        Args:
            messages: List of chat messages
            model: Model alias or ID
            tools: Optional list of tool definitions
            tool_choice: How to handle tool selection
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            
        Returns:
            Chat completion response
        """
        client = self.get_client(model)
        
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream
        }
        
        # Add tools if provided (for tool-calling models)
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
            
        try:
            response = client.chat.completions.create(**kwargs)
            return response
        except Exception as e:
            logger.error(f"Error in chat completion: {e}")
            raise
            
    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        tools: List[Dict[str, Any]],
        tool_executors: Dict[str, callable],
        max_iterations: int = 5,
        temperature: float = 0.7
    ) -> Dict[str, Any]:
        """
        Run a chat completion with automatic tool execution loop.
        
        This implements the full tool-calling workflow:
        1. Send message with tool definitions
        2. If model requests tool calls, execute them
        3. Feed results back to model
        4. Repeat until model provides final answer
        
        Args:
            messages: Initial messages
            model: Model alias
            tools: Tool definitions
            tool_executors: Dict mapping tool names to callable functions
            max_iterations: Maximum tool-calling iterations
            temperature: Sampling temperature
            
        Returns:
            Dict with final response and tool call history
        """
        import json
        
        conversation = messages.copy()
        tool_calls_history = []
        
        for iteration in range(max_iterations):
            response = self.chat_completion(
                messages=conversation,
                model=model,
                tools=tools,
                temperature=temperature
            )
            
            message = response.choices[0].message
            
            # Check if there are tool calls
            if message.tool_calls:
                # Add assistant message with tool calls to conversation
                conversation.append({
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        }
                        for tc in message.tool_calls
                    ]
                })
                
                # Execute each tool call
                for tool_call in message.tool_calls:
                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)
                    
                    logger.info(f"Executing tool: {tool_name} with args: {tool_args}")
                    
                    # Execute the tool
                    if tool_name in tool_executors:
                        try:
                            result = tool_executors[tool_name](**tool_args)
                        except Exception as e:
                            result = f"Error executing {tool_name}: {str(e)}"
                    else:
                        result = f"Unknown tool: {tool_name}"
                    
                    tool_calls_history.append({
                        "tool": tool_name,
                        "args": tool_args,
                        "result": result
                    })
                    
                    # Add tool result to conversation
                    conversation.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result) if not isinstance(result, str) else result
                    })
            else:
                # No tool calls - we have the final answer
                return {
                    "response": message.content,
                    "tool_calls": tool_calls_history,
                    "iterations": iteration + 1
                }
        
        # Max iterations reached
        return {
            "response": message.content if message else "Max iterations reached",
            "tool_calls": tool_calls_history,
            "iterations": max_iterations,
            "warning": "Max tool-calling iterations reached"
        }
    
    def simple_chat(
        self,
        prompt: str,
        model: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048
    ) -> str:
        """
        Simple chat completion without tools.
        
        Args:
            prompt: User prompt
            model: Model alias
            system_prompt: Optional system prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            
        Returns:
            Model response text
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
            
        messages.append({"role": "user", "content": prompt})
        
        response = self.chat_completion(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content


# Global instance for convenience
_manager: Optional[FoundryLocalManager] = None

def get_foundry_manager(
    endpoint: str = "http://127.0.0.1:51280/v1",
    api_key: str = ""
) -> FoundryLocalManager:
    """
    Get or create the global Foundry Local manager instance.
    
    Args:
        endpoint: Foundry Local endpoint
        api_key: Optional API key
        
    Returns:
        FoundryLocalManager instance
    """
    global _manager
    
    if _manager is None:
        _manager = FoundryLocalManager(endpoint=endpoint, api_key=api_key)
        
    return _manager
