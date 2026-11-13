"""
Network Agent - Private network API calls and data fetching
"""
import logging
import json
from typing import Dict, Any, List, Optional
from urllib.parse import urlparse

from .base_agent import BaseAgent, AgentResponse

logger = logging.getLogger(__name__)


class NetworkAgent(BaseAgent):
    """
    Network Agent for making private network API calls.
    
    Capabilities:
    - HTTP/REST API calls to internal services
    - Data fetching and transformation
    - Secure internal network access
    """
    
    def __init__(
        self,
        name: str = "Network Agent",
        description: str = "Make API calls to internal network services",
        model: str = "phi-3-mini-4k",
        api_endpoints: Optional[Dict[str, str]] = None,
        allowed_hosts: Optional[List[str]] = None,
        default_headers: Optional[Dict[str, str]] = None,
        **kwargs
    ):
        # Network configuration
        self.api_endpoints = api_endpoints or {
            "user_service": "http://localhost:8001",
            "data_service": "http://localhost:8002",
            "inventory_service": "http://localhost:8003",
        }
        
        self.allowed_hosts = allowed_hosts or [
            "localhost",
            "127.0.0.1",
            "*.local",
            "*.internal",
        ]
        
        self.default_headers = default_headers or {
            "Content-Type": "application/json",
            "X-Internal-Request": "true",
        }
        
        self._http_client = None
        
        super().__init__(name=name, description=description, model=model, **kwargs)
        
    def _get_http_client(self):
        """Lazy initialization of HTTP client"""
        if self._http_client is None:
            try:
                import httpx
                self._http_client = httpx.Client(timeout=30.0)
            except ImportError:
                logger.warning("httpx not installed, using urllib")
                self._http_client = "urllib"
        return self._http_client
        
    def _register_tools(self) -> None:
        """Register network-specific tools"""
        
        # Tool: HTTP GET request
        self.add_tool(
            name="http_get",
            description="Make an HTTP GET request to an internal API endpoint",
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full URL or endpoint path to call"
                    },
                    "service": {
                        "type": "string",
                        "description": "The service name (user_service, data_service, inventory_service)",
                        "enum": list(self.api_endpoints.keys())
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
                "required": []
            },
            executor=self._http_get
        )
        
        # Tool: HTTP POST request
        self.add_tool(
            name="http_post",
            description="Make an HTTP POST request to an internal API endpoint",
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full URL to call"
                    },
                    "service": {
                        "type": "string",
                        "description": "The service name",
                        "enum": list(self.api_endpoints.keys())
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
                "required": []
            },
            executor=self._http_post
        )
        
        # Tool: List available services
        self.add_tool(
            name="list_services",
            description="List all available internal API services",
            parameters={
                "type": "object",
                "properties": {},
                "required": []
            },
            executor=self._list_services
        )
        
        # Tool: Check service health
        self.add_tool(
            name="check_service_health",
            description="Check if an internal service is healthy and responding",
            parameters={
                "type": "object",
                "properties": {
                    "service": {
                        "type": "string",
                        "description": "The service name to check",
                        "enum": list(self.api_endpoints.keys())
                    }
                },
                "required": ["service"]
            },
            executor=self._check_service_health
        )
        
    def _is_allowed_host(self, url: str) -> bool:
        """Check if the URL host is in the allowed list"""
        parsed = urlparse(url)
        host = parsed.hostname or ""
        
        for allowed in self.allowed_hosts:
            if allowed.startswith("*"):
                # Wildcard matching
                suffix = allowed[1:]  # Remove *
                if host.endswith(suffix) or host == suffix.lstrip("."):
                    return True
            elif host == allowed:
                return True
                
        return False
        
    def _build_url(self, url: str = None, service: str = None, path: str = None) -> str:
        """Build the full URL from components"""
        if url:
            return url
            
        if service and service in self.api_endpoints:
            base = self.api_endpoints[service]
            if path:
                return f"{base.rstrip('/')}/{path.lstrip('/')}"
            return base
            
        raise ValueError("Must provide either 'url' or 'service' with 'path'")
        
    def _http_get(
        self,
        url: str = None,
        service: str = None,
        path: str = None,
        params: Dict[str, Any] = None
    ) -> str:
        """Tool: Make HTTP GET request"""
        try:
            full_url = self._build_url(url, service, path)
            
            if not self._is_allowed_host(full_url):
                return json.dumps({
                    "status": "error",
                    "message": f"Host not allowed: {full_url}"
                })
                
            client = self._get_http_client()
            
            if client == "urllib":
                # Fallback to urllib
                import urllib.request
                import urllib.parse
                
                if params:
                    full_url = f"{full_url}?{urllib.parse.urlencode(params)}"
                    
                req = urllib.request.Request(full_url, headers=self.default_headers)
                
                try:
                    with urllib.request.urlopen(req, timeout=30) as response:
                        data = response.read().decode('utf-8')
                        return json.dumps({
                            "status": "success",
                            "url": full_url,
                            "status_code": response.status,
                            "data": json.loads(data) if data else None
                        })
                except urllib.error.URLError as e:
                    return json.dumps({
                        "status": "error",
                        "url": full_url,
                        "message": str(e)
                    })
            else:
                # Use httpx
                response = client.get(full_url, params=params, headers=self.default_headers)
                
                try:
                    data = response.json()
                except:
                    data = response.text
                    
                return json.dumps({
                    "status": "success" if response.is_success else "error",
                    "url": full_url,
                    "status_code": response.status_code,
                    "data": data
                }, indent=2)
                
        except Exception as e:
            logger.error(f"HTTP GET error: {e}")
            return json.dumps({
                "status": "error",
                "message": str(e)
            })
            
    def _http_post(
        self,
        url: str = None,
        service: str = None,
        path: str = None,
        body: Dict[str, Any] = None
    ) -> str:
        """Tool: Make HTTP POST request"""
        try:
            full_url = self._build_url(url, service, path)
            
            if not self._is_allowed_host(full_url):
                return json.dumps({
                    "status": "error",
                    "message": f"Host not allowed: {full_url}"
                })
                
            client = self._get_http_client()
            
            if client == "urllib":
                # Fallback to urllib
                import urllib.request
                
                data = json.dumps(body or {}).encode('utf-8')
                req = urllib.request.Request(
                    full_url,
                    data=data,
                    headers=self.default_headers,
                    method='POST'
                )
                
                try:
                    with urllib.request.urlopen(req, timeout=30) as response:
                        resp_data = response.read().decode('utf-8')
                        return json.dumps({
                            "status": "success",
                            "url": full_url,
                            "status_code": response.status,
                            "data": json.loads(resp_data) if resp_data else None
                        })
                except urllib.error.URLError as e:
                    return json.dumps({
                        "status": "error",
                        "url": full_url,
                        "message": str(e)
                    })
            else:
                # Use httpx
                response = client.post(
                    full_url,
                    json=body,
                    headers=self.default_headers
                )
                
                try:
                    data = response.json()
                except:
                    data = response.text
                    
                return json.dumps({
                    "status": "success" if response.is_success else "error",
                    "url": full_url,
                    "status_code": response.status_code,
                    "data": data
                }, indent=2)
                
        except Exception as e:
            logger.error(f"HTTP POST error: {e}")
            return json.dumps({
                "status": "error",
                "message": str(e)
            })
            
    def _list_services(self) -> str:
        """Tool: List available services"""
        services = [
            {
                "name": name,
                "base_url": url,
                "description": f"Internal {name.replace('_', ' ')} API"
            }
            for name, url in self.api_endpoints.items()
        ]
        
        return json.dumps({
            "status": "success",
            "services": services
        }, indent=2)
        
    def _check_service_health(self, service: str) -> str:
        """Tool: Check service health"""
        if service not in self.api_endpoints:
            return json.dumps({
                "status": "error",
                "message": f"Unknown service: {service}"
            })
            
        base_url = self.api_endpoints[service]
        health_url = f"{base_url.rstrip('/')}/health"
        
        # Try common health check endpoints
        for endpoint in ["/health", "/healthz", "/api/health", "/status", "/"]:
            try:
                result = self._http_get(url=f"{base_url.rstrip('/')}{endpoint}")
                result_data = json.loads(result)
                
                if result_data.get("status") == "success":
                    return json.dumps({
                        "status": "healthy",
                        "service": service,
                        "endpoint": endpoint,
                        "response": result_data.get("data")
                    })
            except:
                continue
                
        return json.dumps({
            "status": "unhealthy",
            "service": service,
            "message": "Could not reach any health endpoints"
        })
        
    def execute(self, query: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Execute a network query.
        
        Args:
            query: User's request for network/API operations
            context: Optional context from orchestrator
            
        Returns:
            AgentResponse with the result
        """
        try:
            # Build messages for the LLM with tool-calling
            messages = [
                {
                    "role": "system",
                    "content": self.get_system_prompt()
                },
                {
                    "role": "user",
                    "content": query
                }
            ]
            
            # Let the LLM decide which tools to use
            result = self.chat(messages, use_tools=True)
            
            return AgentResponse(
                success=True,
                content=result["response"],
                metadata={
                    "tool_calls": result.get("tool_calls", []),
                    "iterations": result.get("iterations", 1)
                }
            )
            
        except Exception as e:
            logger.error(f"Network Agent error: {e}")
            return AgentResponse(
                success=False,
                content="",
                error=str(e)
            )
            
    def get_system_prompt(self) -> str:
        services_info = "\n".join([
            f"- {name}: {url}"
            for name, url in self.api_endpoints.items()
        ])
        
        return f"""You are a Network Agent specialized in making API calls to internal services.

Available Internal Services:
{services_info}

Your capabilities:
- Make HTTP GET/POST requests to internal APIs
- Check service health and availability
- Fetch and transform data from internal services

Guidelines:
- Only access allowed internal endpoints
- Use appropriate HTTP methods (GET for retrieval, POST for creating/updating)
- Handle errors gracefully and report them clearly
- Format response data for easy consumption

When making API calls, prefer using the 'service' and 'path' parameters over raw URLs for better security."""
