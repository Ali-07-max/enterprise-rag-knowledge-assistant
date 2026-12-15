"""Conversation intent definitions."""

from enum import StrEnum


class Intent(StrEnum):
    """Supported deterministic conversation intents."""

    GREETING = "greeting"
    GRATITUDE = "gratitude"
    FAREWELL = "farewell"
    ACKNOWLEDGEMENT = "acknowledgement"
    IDENTITY = "identity"
    CAPABILITIES = "capabilities"
    SMALL_TALK = "small_talk"
    HELP = "help"
    KNOWLEDGE_QUERY = "knowledge_query"
