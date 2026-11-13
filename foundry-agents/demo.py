#!/usr/bin/env python3
"""
Demo script showcasing the Foundry Local Multi-Agent System
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from orchestrator import MultiAgentOrchestrator
from agents import RAGAgent, NetworkAgent, GeneralAgent


def demo_individual_agents():
    """Demo individual agents"""
    print("\n" + "=" * 60)
    print("INDIVIDUAL AGENT DEMOS")
    print("=" * 60)
    
    # Demo RAG Agent
    print("\n📚 RAG Agent Demo")
    print("-" * 40)
    rag_agent = RAGAgent()
    rag_agent.load_documents()
    
    # List available documents
    print("Available documents in knowledge base:")
    result = rag_agent._list_documents()
    print(result)
    
    # Demo Network Agent
    print("\n🌐 Network Agent Demo")
    print("-" * 40)
    network_agent = NetworkAgent()
    
    # List services
    print("Available services:")
    result = network_agent._list_services()
    print(result)
    
    # Demo General Agent
    print("\n💬 General Agent Demo")
    print("-" * 40)
    general_agent = GeneralAgent()
    response = general_agent.execute("What are the key benefits of local AI models?")
    print(f"Response: {response.content}")


def demo_orchestrator():
    """Demo the full orchestrator system"""
    print("\n" + "=" * 60)
    print("ORCHESTRATOR DEMO")
    print("=" * 60)
    
    orchestrator = MultiAgentOrchestrator()
    
    test_queries = [
        # General queries (should route to General Agent)
        "Hello! What can you help me with?",
        "Explain microservices architecture in simple terms",
        
        # RAG queries (should route to RAG Agent)
        "Search for any documents about APIs",
        "What information do we have in the knowledge base?",
        
        # Network queries (should route to Network Agent)
        "What internal services are available?",
        "Check if the user service is healthy",
    ]
    
    for query in test_queries:
        print(f"\n{'─' * 50}")
        print(f"🔵 Query: {query}")
        
        try:
            response = orchestrator.run(query)
            print(f"🟢 Response: {response[:500]}...")
        except Exception as e:
            print(f"🔴 Error: {e}")


def demo_tool_calling():
    """Demo tool calling capabilities"""
    print("\n" + "=" * 60)
    print("TOOL CALLING DEMO")
    print("=" * 60)
    
    from foundry_manager import get_foundry_manager
    
    manager = get_foundry_manager()
    
    # Define simple tools
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "The city name"
                        }
                    },
                    "required": ["city"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Perform a calculation",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Math expression to evaluate"
                        }
                    },
                    "required": ["expression"]
                }
            }
        }
    ]
    
    def get_weather(city: str) -> str:
        return f"The weather in {city} is sunny and 22°C"
        
    def calculate(expression: str) -> str:
        try:
            result = eval(expression)  # Note: Use safe eval in production!
            return f"Result: {result}"
        except:
            return "Invalid expression"
            
    tool_executors = {
        "get_weather": get_weather,
        "calculate": calculate
    }
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant with access to weather and calculator tools."},
        {"role": "user", "content": "What's the weather in Paris, and what is 15 * 7?"}
    ]
    
    print("\nRunning tool-calling demo...")
    print(f"Query: What's the weather in Paris, and what is 15 * 7?")
    
    try:
        result = manager.chat_with_tools(
            messages=messages,
            model="qwen2.5-7b",
            tools=tools,
            tool_executors=tool_executors
        )
        
        print(f"\nTool calls made: {len(result.get('tool_calls', []))}")
        for tc in result.get('tool_calls', []):
            print(f"  - {tc['tool']}: {tc['args']} → {tc['result']}")
            
        print(f"\nFinal response: {result['response']}")
        
    except Exception as e:
        print(f"Error: {e}")


def main():
    print("""
╔══════════════════════════════════════════════════════════╗
║     FOUNDRY LOCAL MULTI-AGENT SYSTEM - DEMO              ║
║                                                          ║
║  A fully local AI system with:                           ║
║  • Parent Orchestrator for intent routing                ║
║  • RAG Agent for document search                         ║
║  • Network Agent for API calls                           ║
║  • General Agent for conversation                        ║
╚══════════════════════════════════════════════════════════╝
    """)
    
    print("\nSelect demo to run:")
    print("1. Individual Agents Demo")
    print("2. Full Orchestrator Demo")
    print("3. Tool Calling Demo")
    print("4. Run All Demos")
    print("5. Interactive Mode")
    
    choice = input("\nEnter choice (1-5): ").strip()
    
    if choice == "1":
        demo_individual_agents()
    elif choice == "2":
        demo_orchestrator()
    elif choice == "3":
        demo_tool_calling()
    elif choice == "4":
        demo_individual_agents()
        demo_orchestrator()
        demo_tool_calling()
    elif choice == "5":
        orchestrator = MultiAgentOrchestrator()
        try:
            orchestrator.run_interactive()
        except ImportError:
            from orchestrator import run_simple_interactive
            run_simple_interactive()
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
