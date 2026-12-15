"""Deterministic responses for simple conversational intents."""

from enterprise_rag.conversation.intents import Intent

RESPONSES: dict[Intent, str] = {
    Intent.GREETING: (
        "Hello! How can I help you today? "
        "You can ask me questions about your organization's "
        "documents, policies, and knowledge base."
    ),
    Intent.GRATITUDE: ("You're very welcome! Let me know if you need help with anything else."),
    Intent.FAREWELL: (
        "Goodbye! Feel free to come back whenever you need help with your organization's knowledge."
    ),
    Intent.ACKNOWLEDGEMENT: ("Glad that helps. Let me know what you'd like to explore next."),
    Intent.IDENTITY: (
        "I'm your organization's knowledge assistant. "
        "I help answer questions using information in the connected "
        "knowledge base."
    ),
    Intent.CAPABILITIES: (
        "I can answer questions, summarize documents, and compare "
        "information in the connected knowledge base. "
        "I'll provide supporting sources and let you know when "
        "the available evidence is insufficient."
    ),
    Intent.SMALL_TALK: (
        "I'm here and ready to help. What would you like to know "
        "about your organization's documents?"
    ),
    Intent.HELP: (
        "Ask me a natural-language question about your organization's "
        "documents, policies, or procedures. You can also ask me to "
        "summarize or compare information. I'll include supporting "
        "sources when available."
    ),
}


def response_for(intent: Intent) -> str:
    """Return the predefined response for a conversational intent."""

    if intent not in RESPONSES:
        raise ValueError(f"No deterministic response configured for {intent}.")

    return RESPONSES[intent]
