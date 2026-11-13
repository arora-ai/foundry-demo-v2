"""
Industrial CLARA v1.0 – General Agent
Handles conversational queries that don't match SOP or handover intent.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from langchain_openai import ChatOpenAI

from config import FOUNDRY_ENDPOINT, MODELS

logger = logging.getLogger(__name__)


class GeneralAgent:
    """Conversational fallback agent for general factory questions."""

    def __init__(self):
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            self._llm = ChatOpenAI(
                base_url=FOUNDRY_ENDPOINT,
                api_key="not-needed",
                model=MODELS["general_agent"],
                temperature=0.7,
                max_tokens=512,
                timeout=180,
            )
        return self._llm

    def answer(self, question: str) -> Dict[str, Any]:
        system_prompt = (
            "You are Industrial CLARA, a helpful AI assistant at an EV battery gigafactory.\n"
            "You help operators, supervisors, and managers with general factory questions.\n"
            "Be concise and practical. If a question is about SOPs or shift handover,\n"
            "tell the user you can help with that — they should ask specifically.\n"
            "Never make up safety-critical information.\n"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        llm = self._get_llm()
        response = llm.invoke(messages)

        return {
            "answer": response.content,
            "sources": [],
        }
