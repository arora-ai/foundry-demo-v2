"""
Network Tools - Reusable tool definitions for network/API operations
"""
from typing import Dict, Any, List, Optional
import json


class NetworkToolkit:
    """
    Collection of network-related tool definitions and utilities.
    These can be used by any agent that needs network/API capabilities.
    """
    
    @staticmethod
    def get_http_get_tool_definition(available_services: Optional[List[str]] = None) -> Dict[str, Any]:
        """Get the tool definition for HTTP GET requests"""
        service_enum = available_services or ["user_service", "data_service", "inventory_service"]
        
        return {
            "type": "function",
            "function": {
                "name": "http_get",
                "description": "Make an HTTP GET request to an internal API endpoint",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {
                            "type": "string",
                            "description": "The internal service to call",
                            "enum": service_enum
                        },
                        "path": {
                            "type": "string",
                            "description": "The API path (e.g., /api/users)"
                        },
                        "params": {
                            "type": "object",
                            "description": "Query parameters as key-value pairs"
                        }
                    },
                    "required": ["service", "path"]
                }
            }
        }
    
    @staticmethod
    def get_http_post_tool_definition(available_services: Optional[List[str]] = None) -> Dict[str, Any]:
        """Get the tool definition for HTTP POST requests"""
        service_enum = available_services or ["user_service", "data_service", "inventory_service"]
        
        return {
            "type": "function",
            "function": {
                "name": "http_post",
                "description": "Make an HTTP POST request to an internal API endpoint",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {
                            "type": "string",
                            "description": "The internal service to call",
                            "enum": service_enum
                        },
                        "path": {
                            "type": "string",
                            "description": "The API path"
                        },
                        "body": {
                            "type": "object",
                            "description": "The request body as JSON"
                        }
                    },
                    "required": ["service", "path"]
                }
            }
        }
    
    @staticmethod
    def get_list_services_tool_definition() -> Dict[str, Any]:
        """Get the tool definition for listing available services"""
        return {
            "type": "function",
            "function": {
                "name": "list_services",
                "description": "List all available internal API services and their endpoints",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }
    
    @staticmethod
    def get_health_check_tool_definition(available_services: Optional[List[str]] = None) -> Dict[str, Any]:
        """Get the tool definition for service health checks"""
        service_enum = available_services or ["user_service", "data_service", "inventory_service"]
        
        return {
            "type": "function",
            "function": {
                "name": "check_service_health",
                "description": "Check if an internal service is healthy and responding",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {
                            "type": "string",
                            "description": "The service to check",
                            "enum": service_enum
                        }
                    },
                    "required": ["service"]
                }
            }
        }
    
    @staticmethod
    def get_all_tool_definitions(available_services: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Get all network tool definitions"""
        return [
            NetworkToolkit.get_http_get_tool_definition(available_services),
            NetworkToolkit.get_http_post_tool_definition(available_services),
            NetworkToolkit.get_list_services_tool_definition(),
            NetworkToolkit.get_health_check_tool_definition(available_services)
        ]


# Utility functions for network operations

def format_api_response(
    status_code: int,
    data: Any,
    url: str = "",
    error: str = ""
) -> str:
    """
    Format an API response for display or LLM processing.
    
    Args:
        status_code: HTTP status code
        data: Response data
        url: Request URL
        error: Error message if any
        
    Returns:
        Formatted JSON string
    """
    response = {
        "status": "success" if 200 <= status_code < 300 else "error",
        "status_code": status_code
    }
    
    if url:
        response["url"] = url
        
    if error:
        response["error"] = error
    else:
        response["data"] = data
        
    return json.dumps(response, indent=2)


def validate_url(url: str, allowed_hosts: List[str]) -> bool:
    """
    Validate that a URL is in the allowed hosts list.
    
    Args:
        url: URL to validate
        allowed_hosts: List of allowed host patterns
        
    Returns:
        True if URL is allowed, False otherwise
    """
    from urllib.parse import urlparse
    
    parsed = urlparse(url)
    host = parsed.hostname or ""
    
    for allowed in allowed_hosts:
        if allowed.startswith("*"):
            # Wildcard matching
            suffix = allowed[1:].lstrip(".")
            if host.endswith(suffix) or host == suffix:
                return True
        elif host == allowed:
            return True
            
    return False


def build_headers(
    base_headers: Dict[str, str],
    auth_token: Optional[str] = None,
    content_type: str = "application/json"
) -> Dict[str, str]:
    """
    Build request headers.
    
    Args:
        base_headers: Base headers to include
        auth_token: Optional authentication token
        content_type: Content-Type header value
        
    Returns:
        Complete headers dictionary
    """
    headers = base_headers.copy()
    headers["Content-Type"] = content_type
    
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
        
    return headers
