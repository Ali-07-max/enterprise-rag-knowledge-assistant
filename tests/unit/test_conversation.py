"""Tests for deterministic conversation routing."""

import pytest

from enterprise_rag.conversation.intent_classifier import IntentClassifier
from enterprise_rag.conversation.intents import Intent
from enterprise_rag.conversation.orchestrator import ConversationOrchestrator
from enterprise_rag.conversation.responses import response_for
from enterprise_rag.llm.service import ChatResult


class FakeKnowledgeService:
    """Track requests forwarded to the knowledge pipeline."""

    def __init__(self):
        self.calls = []

    def ask(self, question: str) -> ChatResult:
        self.calls.append(question)

        return ChatResult(
            answer="Employees receive 20 annual leave days. [S1]",
            citations=(),
            abstained=False,
        )


@pytest.fixture
def classifier():
    return IntentClassifier()


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Hello!", Intent.GREETING),
        ("Good morning", Intent.GREETING),
        ("Thank you!", Intent.GRATITUDE),
        ("Much appreciated", Intent.GRATITUDE),
        ("Goodbye!", Intent.FAREWELL),
        ("See you later", Intent.FAREWELL),
        ("Okay", Intent.ACKNOWLEDGEMENT),
        ("Got it!", Intent.ACKNOWLEDGEMENT),
        ("Who are you?", Intent.IDENTITY),
        ("What can you do?", Intent.CAPABILITIES),
        ("How are you?", Intent.SMALL_TALK),
        ("Help me", Intent.HELP),
        ("What is our leave policy?", Intent.KNOWLEDGE_QUERY),
        (
            "Hello, what is our leave policy?",
            Intent.KNOWLEDGE_QUERY,
        ),
        (
            "Thank you, explain our leave policy.",
            Intent.KNOWLEDGE_QUERY,
        ),
        (
            "Can you summarize the employee handbook?",
            Intent.KNOWLEDGE_QUERY,
        ),
    ],
)
def test_classifies_messages(classifier, message, expected):
    assert classifier.classify(message) == expected


def test_classifier_rejects_empty_message(classifier):
    with pytest.raises(ValueError, match="must not be empty"):
        classifier.classify("   ")


@pytest.mark.parametrize(
    "intent",
    [
        Intent.GREETING,
        Intent.GRATITUDE,
        Intent.FAREWELL,
        Intent.ACKNOWLEDGEMENT,
        Intent.IDENTITY,
        Intent.CAPABILITIES,
        Intent.SMALL_TALK,
        Intent.HELP,
    ],
)
def test_conversation_intents_do_not_call_knowledge_service(intent):
    knowledge_service = FakeKnowledgeService()
    orchestrator = ConversationOrchestrator(knowledge_service)

    result = orchestrator.ask(
        {
            Intent.GREETING: "Hello!",
            Intent.GRATITUDE: "Thank you!",
            Intent.FAREWELL: "Goodbye!",
            Intent.ACKNOWLEDGEMENT: "Okay",
            Intent.IDENTITY: "Who are you?",
            Intent.CAPABILITIES: "What can you do?",
            Intent.SMALL_TALK: "How are you?",
            Intent.HELP: "Help me",
        }[intent]
    )

    assert result.answer == response_for(intent)
    assert result.citations == ()
    assert result.abstained is False
    assert knowledge_service.calls == []


def test_knowledge_question_is_forwarded_to_rag():
    knowledge_service = FakeKnowledgeService()
    orchestrator = ConversationOrchestrator(knowledge_service)

    question = "How many annual leave days do employees receive?"

    result = orchestrator.ask(question)

    assert result.answer == "Employees receive 20 annual leave days. [S1]"
    assert knowledge_service.calls == [question]


def test_mixed_greeting_and_question_is_forwarded_to_rag():
    knowledge_service = FakeKnowledgeService()
    orchestrator = ConversationOrchestrator(knowledge_service)

    question = "Hello, how many annual leave days do employees receive?"

    result = orchestrator.ask(question)

    assert knowledge_service.calls == [question]
    assert result.abstained is False


def test_orchestrator_rejects_empty_message():
    knowledge_service = FakeKnowledgeService()
    orchestrator = ConversationOrchestrator(knowledge_service)

    with pytest.raises(ValueError, match="must not be empty"):
        orchestrator.ask("")

    assert knowledge_service.calls == []
