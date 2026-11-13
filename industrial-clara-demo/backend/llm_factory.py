"""
Central chat-model factory for Industrial CLARA.

Swap the whole backend between Foundry Local (edge, default) and Azure
(cloud) with the LLM_PROVIDER env var — the UI and every agent stay identical.

    LLM_PROVIDER=foundry_local   (default)  -> local qwen via FOUNDRY_ENDPOINT
    LLM_PROVIDER=azure                       -> Azure AI Foundry / Azure OpenAI

Azure authentication uses an Entra ID token (az login / DefaultAzureCredential)
unless AZURE_OPENAI_API_KEY is set, in which case the key is used. No secret is
ever stored in code.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any

import config

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _azure_token_provider():
    """Bearer-token provider that prefers the fast az-login (CLI) credential,
    falling back to the full DefaultAzureCredential chain (managed identity,
    env, etc.) for non-developer environments."""
    from azure.identity import (
        AzureCliCredential,
        ChainedTokenCredential,
        DefaultAzureCredential,
        get_bearer_token_provider,
    )

    credential = ChainedTokenCredential(AzureCliCredential(), DefaultAzureCredential())
    return get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )


def prewarm() -> None:
    """Fetch an Azure token up front so the first user request isn't delayed by
    credential discovery. No-op for foundry_local or when an API key is used."""
    if config.LLM_PROVIDER == "azure" and not os.getenv("AZURE_OPENAI_API_KEY"):
        _azure_token_provider()()  # calling the provider triggers the token fetch
        logger.info("Azure Entra ID token warmed up ✓")


def make_llm(role: str, **kwargs: Any):
    """
    Build a chat model for the given agent role using the active provider.

    Extra kwargs (temperature, max_tokens, timeout, model_kwargs, …) are passed
    straight through to the underlying LangChain client, so call sites read the
    same regardless of provider.
    """
    if config.LLM_PROVIDER == "azure":
        from langchain_openai import AzureChatOpenAI

        deployment = config.AZURE_DEPLOYMENTS.get(role, config.AZURE_DEPLOYMENTS["default"])
        auth: dict[str, Any] = {}
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        if api_key:
            auth["api_key"] = api_key
        else:
            auth["azure_ad_token_provider"] = _azure_token_provider()

        logger.info("LLM[%s] provider=azure deployment=%s", role, deployment)
        return AzureChatOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            azure_deployment=deployment,
            api_version=config.AZURE_OPENAI_API_VERSION,
            **auth,
            **kwargs,
        )

    # Default: Foundry Local (edge, OpenAI-compatible).
    from langchain_openai import ChatOpenAI

    logger.info("LLM[%s] provider=foundry_local model=%s", role, config.MODELS[role])
    return ChatOpenAI(
        base_url=config.FOUNDRY_ENDPOINT,
        api_key="not-needed",
        model=config.MODELS[role],
        **kwargs,
    )
