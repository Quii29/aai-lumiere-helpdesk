"""Lumiere Helpdesk Agent package."""

from lumiere.config import LLMSettings, create_chat_model, load_llm_settings
from lumiere.schemas import IntentClassification, IntentType, classify_intent
from lumiere.tools import READ_ONLY_TOOLS, TOOLS_BY_NAME, check_inventory, lookup_order

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "LLMSettings",
    "IntentClassification",
    "IntentType",
    "READ_ONLY_TOOLS",
    "TOOLS_BY_NAME",
    "check_inventory",
    "classify_intent",
    "create_chat_model",
    "load_llm_settings",
    "lookup_order",
]
