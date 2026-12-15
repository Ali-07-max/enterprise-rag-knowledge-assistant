"""Deterministic classification of simple conversational messages."""

import re

from enterprise_rag.conversation.intents import Intent

INTENT_PATTERNS: tuple[tuple[Intent, re.Pattern[str]], ...] = (
    (
        Intent.GREETING,
        re.compile(
            r"(?:hi|hello|hey)(?: there)?|"
            r"good (?:morning|afternoon|evening)",
        ),
    ),
    (
        Intent.GRATITUDE,
        re.compile(
            r"(?:thanks(?: a lot| so much)?|"
            r"thank you(?: so much| very much)?|"
            r"much appreciated|i appreciate it)",
        ),
    ),
    (
        Intent.FAREWELL,
        re.compile(
            r"(?:bye|goodbye|see you(?: later)?|"
            r"talk to you later|take care|"
            r"have a good (?:day|evening))",
        ),
    ),
    (
        Intent.ACKNOWLEDGEMENT,
        re.compile(
            r"(?:ok|okay|got it|understood|makes sense|"
            r"alright|all right|sounds good|great|perfect)",
        ),
    ),
    (
        Intent.IDENTITY,
        re.compile(
            r"(?:who are you|what are you|"
            r"what is your name|what's your name)",
        ),
    ),
    (
        Intent.CAPABILITIES,
        re.compile(
            r"(?:what can you do|what do you do|"
            r"what can you help me with|how can you help me)",
        ),
    ),
    (
        Intent.SMALL_TALK,
        re.compile(
            r"(?:how are you|how are you doing|"
            r"how is it going|how's it going)",
        ),
    ),
    (
        Intent.HELP,
        re.compile(
            r"(?:help|help me|how do i use you|"
            r"how do i use this assistant|"
            r"how do i ask you a question)",
        ),
    ),
)


class IntentClassifier:
    """Classify standalone conversational messages without an LLM."""

    @staticmethod
    def normalize(message: str) -> str:
        """Normalize whitespace, casing, and surrounding punctuation."""

        normalized = re.sub(r"\s+", " ", message.strip().casefold())

        return normalized.strip(" \t\r\n.,!?;:")

    def classify(self, message: str) -> Intent:
        """Return a known social intent or default to knowledge retrieval."""

        if not message or not message.strip():
            raise ValueError("Message must not be empty.")

        normalized = self.normalize(message)

        for intent, pattern in INTENT_PATTERNS:
            if pattern.fullmatch(normalized):
                return intent

        return Intent.KNOWLEDGE_QUERY
