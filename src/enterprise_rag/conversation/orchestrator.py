"""Orchestrate conversational and knowledge-query execution paths."""

from enterprise_rag.conversation.intent_classifier import IntentClassifier
from enterprise_rag.conversation.intents import Intent
from enterprise_rag.conversation.responses import response_for
from enterprise_rag.llm.service import ChatResult, RAGChatService


class ConversationOrchestrator:
    """Route user messages to deterministic responses or grounded RAG."""

    def __init__(
        self,
        knowledge_service: RAGChatService,
        intent_classifier: IntentClassifier | None = None,
    ) -> None:
        self.knowledge_service = knowledge_service
        self.intent_classifier = intent_classifier or IntentClassifier()

    def ask(self, question: str) -> ChatResult:
        """Process a message through the appropriate execution path."""

        if not question or not question.strip():
            raise ValueError("Question must not be empty.")

        intent = self.intent_classifier.classify(question)

        if intent == Intent.KNOWLEDGE_QUERY:
            return self.knowledge_service.ask(question)

        return ChatResult(
            answer=response_for(intent),
            citations=(),
            abstained=False,
        )
