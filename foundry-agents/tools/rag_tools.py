"""
RAG Tools - Reusable tool definitions for RAG operations
"""
from typing import Dict, Any, List


class RAGToolkit:
    """
    Collection of RAG-related tool definitions and utilities.
    These can be used by any agent that needs RAG capabilities.
    """
    
    @staticmethod
    def get_search_tool_definition() -> Dict[str, Any]:
        """Get the tool definition for document search"""
        return {
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": "Search through the local knowledge base for relevant documents using semantic similarity",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query to find relevant documents"
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of top results to return",
                            "default": 5
                        },
                        "filter_type": {
                            "type": "string",
                            "description": "Optional file type filter (e.g., 'md', 'txt', 'pdf')",
                        }
                    },
                    "required": ["query"]
                }
            }
        }
    
    @staticmethod
    def get_list_documents_tool_definition() -> Dict[str, Any]:
        """Get the tool definition for listing documents"""
        return {
            "type": "function",
            "function": {
                "name": "list_documents",
                "description": "List all documents available in the knowledge base",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filter_extension": {
                            "type": "string",
                            "description": "Optional file extension filter"
                        }
                    },
                    "required": []
                }
            }
        }
    
    @staticmethod
    def get_read_document_tool_definition() -> Dict[str, Any]:
        """Get the tool definition for reading a specific document"""
        return {
            "type": "function",
            "function": {
                "name": "read_document",
                "description": "Read the full content of a specific document from the knowledge base",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename": {
                            "type": "string",
                            "description": "The name of the document to read"
                        },
                        "start_line": {
                            "type": "integer",
                            "description": "Optional starting line number"
                        },
                        "end_line": {
                            "type": "integer",
                            "description": "Optional ending line number"
                        }
                    },
                    "required": ["filename"]
                }
            }
        }
    
    @staticmethod
    def get_all_tool_definitions() -> List[Dict[str, Any]]:
        """Get all RAG tool definitions"""
        return [
            RAGToolkit.get_search_tool_definition(),
            RAGToolkit.get_list_documents_tool_definition(),
            RAGToolkit.get_read_document_tool_definition()
        ]


# Utility functions for RAG operations

def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    separator: str = "\n"
) -> List[str]:
    """
    Split text into overlapping chunks.
    
    Args:
        text: Text to split
        chunk_size: Target size of each chunk
        chunk_overlap: Overlap between consecutive chunks
        separator: Preferred split point
        
    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        if end < len(text):
            # Try to find a good break point
            break_point = text.rfind(separator, start, end)
            if break_point > start + chunk_size // 2:
                end = break_point + len(separator)
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - chunk_overlap
        if start < 0:
            start = 0
    
    return chunks


def format_search_results(results: List[Dict[str, Any]], max_content_length: int = 500) -> str:
    """
    Format search results for display or LLM context.
    
    Args:
        results: List of search result dictionaries
        max_content_length: Maximum content length per result
        
    Returns:
        Formatted string of results
    """
    if not results:
        return "No results found."
    
    formatted = []
    for i, result in enumerate(results, 1):
        content = result.get("content", "")
        if len(content) > max_content_length:
            content = content[:max_content_length] + "..."
        
        formatted.append(
            f"[Result {i}] Source: {result.get('source', 'Unknown')}\n"
            f"Score: {result.get('score', 0):.3f}\n"
            f"Content: {content}\n"
        )
    
    return "\n".join(formatted)
