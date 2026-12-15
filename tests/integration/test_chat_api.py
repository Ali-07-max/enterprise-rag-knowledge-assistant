"""HTTP integration tests for the conversation API."""

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from enterprise_rag.api.routes.chat import router as chat_router
from enterprise_rag.conversation.intents import Intent
from enterprise_rag.conversation.orchestrator import ConversationOrchestrator
from enterprise_rag.conversation.responses import response_for
from enterprise_rag.llm.service import (
    ABSTENTION_MESSAGE,
    ChatCitation,
    ChatResult,
)


class FakeKnowledgeService:
    """Return controlled knowledge responses without external services."""

    def __init__(self, result: ChatResult):
        self.result = result
        self.calls: list[str] = []

    def ask(self, question: str) -> ChatResult:
        self.calls.append(question)
        return self.result


def build_test_client(result: ChatResult):
    """Build the actual chat route with an injected orchestrator."""

    knowledge_service = FakeKnowledgeService(result)
    orchestrator = ConversationOrchestrator(knowledge_service)

    app = FastAPI()
    app.include_router(chat_router)
    app.state.services = SimpleNamespace(chat=orchestrator)

    return TestClient(app), knowledge_service


def test_greeting_api_response():
    client, knowledge_service = build_test_client(
        ChatResult(
            answer="Unused",
            citations=(),
            abstained=False,
        )
    )

    with client:
        response = client.post(
            "/api/v1/chat",
            json={"question": "Hello!"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "answer": response_for(Intent.GREETING),
        "citations": [],
        "abstained": False,
    }
    assert knowledge_service.calls == []


def test_gratitude_api_response():
    client, knowledge_service = build_test_client(
        ChatResult(
            answer="Unused",
            citations=(),
            abstained=False,
        )
    )

    with client:
        response = client.post(
            "/api/v1/chat",
            json={"question": "Thank you!"},
        )

    assert response.status_code == 200
    assert response.json()["answer"] == response_for(Intent.GRATITUDE)
    assert response.json()["citations"] == []
    assert response.json()["abstained"] is False
    assert knowledge_service.calls == []


def test_knowledge_question_api_response():
    citation = ChatCitation(
        source_id="S1",
        chunk_id="doc-1:0",
        document_id="doc-1",
        filename="employee_handbook.pdf",
        page_number=12,
        excerpt="Employees receive 20 annual leave days.",
        rerank_score=4.5,
    )

    result = ChatResult(
        answer="Employees receive 20 annual leave days. [S1]",
        citations=(citation,),
        abstained=False,
    )

    client, knowledge_service = build_test_client(result)

    question = "How many annual leave days do employees receive?"

    with client:
        response = client.post(
            "/api/v1/chat",
            json={"question": question},
        )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == result.answer
    assert data["abstained"] is False
    assert len(data["citations"]) == 1
    assert data["citations"][0]["filename"] == "employee_handbook.pdf"
    assert data["citations"][0]["source_id"] == "S1"
    assert knowledge_service.calls == [question]


def test_unsupported_question_api_response():
    client, knowledge_service = build_test_client(
        ChatResult(
            answer=ABSTENTION_MESSAGE,
            citations=(),
            abstained=True,
        )
    )

    question = "What was the company's revenue in 2025?"

    # This question is routed to the knowledge service.
    # The fake returns the expected abstention response.
    with client:
        response = client.post(
            "/api/v1/chat",
            json={"question": question},
        )

    assert response.status_code == 200
    assert response.json() == {
        "answer": ABSTENTION_MESSAGE,
        "citations": [],
        "abstained": True,
    }
    assert knowledge_service.calls == [question]


def test_empty_question_returns_validation_error():
    client, knowledge_service = build_test_client(
        ChatResult(
            answer="Unused",
            citations=(),
            abstained=False,
        )
    )

    with client:
        response = client.post(
            "/api/v1/chat",
            json={"question": ""},
        )

    assert response.status_code == 422
    assert knowledge_service.calls == []


def test_whitespace_question_returns_bad_request():
    client, knowledge_service = build_test_client(
        ChatResult(
            answer="Unused",
            citations=(),
            abstained=False,
        )
    )

    with client:
        response = client.post(
            "/api/v1/chat",
            json={"question": "   "},
        )

    assert response.status_code == 400
    assert knowledge_service.calls == []