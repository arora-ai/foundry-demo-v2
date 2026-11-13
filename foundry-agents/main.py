#!/usr/bin/env python3
"""
Main entry point for the Foundry Local Multi-Agent System
"""
import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from orchestrator import MultiAgentOrchestrator, run_simple_interactive
from config import FOUNDRY_CONFIG, KNOWLEDGE_BASE_DIR, LOGGING_CONFIG


def setup_logging(level: str = "INFO"):
    """Configure logging"""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=LOGGING_CONFIG["format"]
    )


def main():
    parser = argparse.ArgumentParser(
        description="Foundry Local Multi-Agent System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Interactive mode
  python main.py --query "Search for project docs"
  python main.py --demo             # Run demo queries
        """
    )
    
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Single query to process (non-interactive mode)"
    )
    
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample queries"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default=FOUNDRY_CONFIG["orchestrator_model"],
        help="Orchestrator model alias"
    )
    
    parser.add_argument(
        "--endpoint",
        type=str,
        default="http://127.0.0.1:51280/v1",
        help="Foundry Local endpoint"
    )
    
    parser.add_argument(
        "--knowledge-base",
        type=str,
        default=str(KNOWLEDGE_BASE_DIR),
        help="Path to knowledge base documents"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Use simple text interface (no rich formatting)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging("DEBUG" if args.verbose else "INFO")
    logger = logging.getLogger(__name__)
    
    # Initialize orchestrator
    logger.info("Initializing Multi-Agent Orchestrator...")
    
    try:
        orchestrator = MultiAgentOrchestrator(
            orchestrator_model=args.model,
            knowledge_base_path=Path(args.knowledge_base),
            foundry_endpoint=args.endpoint
        )
    except Exception as e:
        logger.error(f"Failed to initialize orchestrator: {e}")
        print(f"\nError: {e}")
        print("\nMake sure Foundry Local is running:")
        print("  foundry service start")
        print("  foundry model run qwen2.5-7b")
        sys.exit(1)
    
    # Handle different modes
    if args.demo:
        run_demo(orchestrator)
    elif args.query:
        # Single query mode
        response = orchestrator.run(args.query)
        print(f"\nResponse: {response}")
    else:
        # Interactive mode
        if args.simple:
            run_simple_interactive()
        else:
            try:
                orchestrator.run_interactive()
            except ImportError:
                logger.warning("Rich library not installed, using simple interface")
                run_simple_interactive()


def run_demo(orchestrator: MultiAgentOrchestrator):
    """Run demo queries to showcase the system"""
    print("\n" + "=" * 60)
    print("FOUNDRY LOCAL MULTI-AGENT DEMO")
    print("=" * 60)
    
    demo_queries = [
        ("General Query", "What is the capital of France and why is it significant?"),
        ("RAG Query", "Search the knowledge base for any project documentation"),
        ("Network Query", "List all available internal API services"),
        ("Analysis Query", "Explain the difference between REST and GraphQL APIs"),
    ]
    
    for category, query in demo_queries:
        print(f"\n{'─' * 60}")
        print(f"📋 [{category}]")
        print(f"❓ Query: {query}")
        print("─" * 60)
        
        try:
            response = orchestrator.run(query)
            print(f"✅ Response:\n{response}")
        except Exception as e:
            print(f"❌ Error: {e}")
            
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
