"""
Multi-Agent Orchestrator - Parent agent for intent identification and routing
"""
import logging
import json
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from pathlib import Path

from foundry_manager import FoundryLocalManager, get_foundry_manager
from agents import NetworkAgent, GeneralAgent
from agents.langchain_rag_v2 import LangChainRAGV2  # NEW: LangChain RAG
from agents.base_agent import AgentResponse

logger = logging.getLogger(__name__)


@dataclass
class RoutingDecision:
    """Result of intent classification and routing"""
    intent: str
    agent: str
    confidence: float
    reasoning: str


class MultiAgentOrchestrator:
    """
    Parent Orchestrator Agent for the multi-agent system.
    
    Responsibilities:
    - Analyze user intent
    - Route queries to appropriate child agents
    - Aggregate and format responses
    - Maintain conversation context
    """
    
    def __init__(
        self,
        orchestrator_model: str = "qwen2.5-7b",
        knowledge_base_path: Optional[Path] = None,
        api_endpoints: Optional[Dict[str, str]] = None,
        foundry_endpoint: str = "http://127.0.0.1:51280/v1"
    ):
        """
        Initialize the Multi-Agent Orchestrator.
        
        Args:
            orchestrator_model: Model for the orchestrator (must support tool-calling)
            knowledge_base_path: Path to documents for RAG agent
            api_endpoints: API endpoints for network agent
            foundry_endpoint: Foundry Local service endpoint
        """
        self.model = orchestrator_model
        self.foundry = get_foundry_manager(endpoint=foundry_endpoint)
        
        # Initialize LangChain RAG Agent (NEW - uses official LangChain pattern)
        self.rag = LangChainRAGV2(
            knowledge_base_path=knowledge_base_path or Path("knowledge_base/documents"),
            model="qwen2.5-0.5b-instruct-generic-cpu:4",  # Foundry Local model
            foundry_base_url=foundry_endpoint,
        )
        self.rag.index()  # Index documents on startup
        
        # Initialize other child agents
        self.agents = {
            "network_agent": NetworkAgent(
                model="phi-3-mini-4k",
                api_endpoints=api_endpoints,
                foundry_manager=self.foundry
            ),
            "general_agent": GeneralAgent(
                model="phi-3-mini-4k",
                foundry_manager=self.foundry
            )
        }
        
        # Conversation history
        self.conversation_history: List[Dict[str, Any]] = []
        
        # Register orchestrator tools
        self._tools = self._build_routing_tools()
        self._tool_executors = self._build_tool_executors()
        
        logger.info("Multi-Agent Orchestrator initialized")
        logger.info(f"Available agents: {list(self.agents.keys())}")
        
    def _build_routing_tools(self) -> List[Dict[str, Any]]:
        """Build tool definitions for agent routing"""
        return [
            {
                "type": "function",
                "function": {
                    "name": "route_to_rag_agent",
                    "description": "Route the query to the RAG Agent for searching and retrieving information from local documents and knowledge base. Use this when the user wants to search documents, find information in files, or query the knowledge base.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The query to send to the RAG agent"
                            },
                            "reasoning": {
                                "type": "string",
                                "description": "Brief explanation of why this agent was chosen"
                            }
                        },
                        "required": ["query", "reasoning"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "route_to_network_agent",
                    "description": "Route the query to the Network Agent for making API calls to internal services. Use this when the user wants to fetch data from APIs, call internal services, or perform network operations.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The query to send to the Network agent"
                            },
                            "reasoning": {
                                "type": "string",
                                "description": "Brief explanation of why this agent was chosen"
                            }
                        },
                        "required": ["query", "reasoning"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "route_to_general_agent",
                    "description": "Route the query to the General Agent for conversation, analysis, reasoning, or any general questions. Use this as the default for questions that don't need document search or API calls.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The query to send to the General agent"
                            },
                            "reasoning": {
                                "type": "string",
                                "description": "Brief explanation of why this agent was chosen"
                            }
                        },
                        "required": ["query", "reasoning"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "respond_directly",
                    "description": "Respond directly to simple greetings, clarification questions, or meta-questions about the system without routing to a child agent.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "response": {
                                "type": "string",
                                "description": "The direct response to the user"
                            }
                        },
                        "required": ["response"]
                    }
                }
            }
        ]
        
    def _build_tool_executors(self) -> Dict[str, callable]:
        """Build tool executor functions"""
        return {
            "route_to_rag_agent": lambda query, reasoning: self._execute_rag_agent(query, reasoning),
            "route_to_network_agent": lambda query, reasoning: self._execute_agent("network_agent", query, reasoning),
            "route_to_general_agent": lambda query, reasoning: self._execute_agent("general_agent", query, reasoning),
            "respond_directly": lambda response: {"direct_response": response}
        }
    
    def _execute_rag_agent(self, query: str, reasoning: str) -> Dict[str, Any]:
        """Execute the LangChain RAG agent (NEW)"""
        logger.info(f"Routing to LangChain RAG Agent: {reasoning}")
        
        try:
            # Use the LangChain RAG v2 query method
            result = self.rag.query(query)
            
            return {
                "agent": "rag_agent (LangChain)",
                "success": True,
                "content": result["answer"],
                "metadata": {
                    "sources": result["sources"],
                    "routing_reasoning": reasoning,
                },
                "error": None
            }
        except Exception as e:
            logger.error(f"RAG Agent error: {e}")
            return {
                "agent": "rag_agent (LangChain)",
                "success": False,
                "content": "",
                "metadata": {},
                "error": str(e)
            }
        
    def _execute_agent(self, agent_name: str, query: str, reasoning: str) -> Dict[str, Any]:
        """Execute a child agent and return the result"""
        logger.info(f"Routing to {agent_name}: {reasoning}")
        
        if agent_name not in self.agents:
            return {"error": f"Unknown agent: {agent_name}"}
            
        agent = self.agents[agent_name]
        
        # Build context for the agent
        context = {
            "routing_reasoning": reasoning,
            "conversation_history": self.conversation_history[-5:]  # Last 5 turns
        }
        
        # Execute the agent
        response = agent.execute(query, context)
        
        return {
            "agent": agent_name,
            "success": response.success,
            "content": response.content,
            "metadata": response.metadata,
            "error": response.error
        }
        
    def _get_orchestrator_system_prompt(self) -> str:
        """Get the system prompt for the orchestrator"""
        return """You are the Orchestrator Agent in a multi-agent AI system running entirely on Foundry Local.

Your role is to:
1. Analyze the user's intent
2. Route their query to the most appropriate specialized agent
3. Provide a coherent final response

Available Agents:
1. **RAG Agent** (route_to_rag_agent): 
   - Searches local documents and knowledge base
   - Use for: "find documents about X", "what do we have on Y", "search for Z"
   
2. **Network Agent** (route_to_network_agent):
   - Makes API calls to internal services
   - Use for: "fetch data from API", "call the user service", "get inventory data"
   
3. **General Agent** (route_to_general_agent):
   - General conversation, analysis, reasoning
   - Use for: explanations, analysis, general questions, summarization

Routing Guidelines:
- Document/search queries → RAG Agent
- API/service/data fetch queries → Network Agent  
- General questions/analysis → General Agent
- Simple greetings or meta-questions → respond_directly

Always route to exactly ONE agent for each user query. Analyze the intent carefully and choose the most appropriate agent."""

    def run(
        self,
        user_query: str,
        stream: bool = False
    ) -> str:
        """
        Process a user query through the multi-agent system.
        
        Args:
            user_query: The user's input
            stream: Whether to stream the response
            
        Returns:
            Final response string
        """
        logger.info(f"Processing query: {user_query[:100]}...")
        
        # Add to conversation history
        self.conversation_history.append({
            "role": "user",
            "content": user_query
        })
        
        # Build messages for orchestrator
        messages = [
            {"role": "system", "content": self._get_orchestrator_system_prompt()},
        ]
        
        # Add recent conversation history for context
        for msg in self.conversation_history[-6:-1]:  # Last 5 messages before current
            messages.append(msg)
            
        messages.append({"role": "user", "content": user_query})
        
        # Use tool-calling to route to appropriate agent
        result = self.foundry.chat_with_tools(
            messages=messages,
            model=self.model,
            tools=self._tools,
            tool_executors=self._tool_executors,
            temperature=0.3  # Lower temperature for more consistent routing
        )
        
        # Process the result
        final_response = self._format_response(result, user_query)
        
        # Add to conversation history
        self.conversation_history.append({
            "role": "assistant",
            "content": final_response
        })
        
        return final_response
        
    def _format_response(self, result: Dict[str, Any], original_query: str) -> str:
        """Format the final response from agent execution"""
        
        # Check for direct response
        if result.get("tool_calls"):
            for call in result["tool_calls"]:
                if call.get("tool") == "respond_directly":
                    return call.get("result", {}).get("direct_response", result.get("response", ""))
                    
                # Extract agent response
                agent_result = call.get("result", {})
                if isinstance(agent_result, dict):
                    if agent_result.get("direct_response"):
                        return agent_result["direct_response"]
                    if agent_result.get("content"):
                        return agent_result["content"]
                    if agent_result.get("error"):
                        return f"Error: {agent_result['error']}"
                        
        # Fallback to main response
        return result.get("response", "I apologize, but I couldn't process your request.")
        
    def run_interactive(self) -> None:
        """Run an interactive chat session"""
        from rich.console import Console
        from rich.panel import Panel
        from rich.markdown import Markdown
        
        console = Console()
        
        console.print(Panel(
            "[bold green]Foundry Local Multi-Agent System[/bold green]\n"
            "Type your queries below. Type 'quit' or 'exit' to end.\n"
            "Type 'agents' to list available agents.\n"
            "Type 'clear' to clear conversation history.",
            title="Welcome",
            border_style="green"
        ))
        
        while True:
            try:
                user_input = console.input("\n[bold cyan]You:[/bold cyan] ").strip()
                
                if not user_input:
                    continue
                    
                if user_input.lower() in ['quit', 'exit', 'q']:
                    console.print("[yellow]Goodbye![/yellow]")
                    break
                    
                if user_input.lower() == 'agents':
                    console.print("\n[bold]Available Agents:[/bold]")
                    for name, agent in self.agents.items():
                        console.print(f"  • [cyan]{name}[/cyan]: {agent.description}")
                    continue
                    
                if user_input.lower() == 'clear':
                    self.conversation_history.clear()
                    console.print("[yellow]Conversation history cleared.[/yellow]")
                    continue
                    
                # Process the query
                with console.status("[bold green]Thinking...[/bold green]"):
                    response = self.run(user_input)
                    
                console.print(f"\n[bold green]Assistant:[/bold green]")
                try:
                    console.print(Markdown(response))
                except:
                    console.print(response)
                    
            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted. Goodbye![/yellow]")
                break
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                logger.exception("Error in interactive session")


# Simple text-based interactive mode (without rich)
def run_simple_interactive():
    """Run a simple interactive session without rich library"""
    print("=" * 60)
    print("Foundry Local Multi-Agent System")
    print("=" * 60)
    print("Type your queries below. Type 'quit' to exit.")
    print()
    
    orchestrator = MultiAgentOrchestrator()
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
                
            response = orchestrator.run(user_input)
            print(f"\nAssistant: {response}\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    try:
        orchestrator = MultiAgentOrchestrator()
        orchestrator.run_interactive()
    except ImportError:
        # Fallback if rich is not installed
        run_simple_interactive()
