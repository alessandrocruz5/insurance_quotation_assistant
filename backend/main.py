"""Minimal demo app for the ShieldBase assessment submission."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field

from backend.config import get_settings
from backend.graph.graph import compiled_graph
from backend.graph.nodes.collect_details import collect_details_node
from backend.graph.nodes.generate_quote import generate_quote_node
from backend.graph.nodes.rag_node import rag_node
from backend.graph.nodes.validate import validate_node
from backend.rag.retriever import retrieve_lexical
from backend.graph.state import GraphState, create_initial_state

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="ShieldBase Insurance Quotation Assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_SESSIONS: dict[str, GraphState] = {}
_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    mode: str
    quote_step: str
    insurance_type: str | None
    validation_errors: list[str]
    quote_result: dict | None


def _get_session(session_id: str) -> GraphState:
    state = _SESSIONS.get(session_id)
    if state is None:
        logger.info("Creating new session: %s", session_id)
        state = create_initial_state()
        _SESSIONS[session_id] = state
    return state


def _assistant_reply(messages: list[BaseMessage], previous_count: int) -> str:
    new_messages = messages[previous_count + 1 :]
    parts = [message.content for message in new_messages if isinstance(message, AIMessage)]
    return "\n\n".join(parts) if parts else "No assistant reply was generated."


def _serialize_message(message: BaseMessage) -> dict[str, str]:
    role = "assistant"
    if isinstance(message, HumanMessage):
        role = "user"
    return {"role": role, "content": str(message.content)}


def _serialize_state(state: GraphState) -> dict[str, object]:
    return {
        "messages": [_serialize_message(message) for message in state["messages"]],
        "user_input": state["user_input"],
        "mode": state["mode"],
        "previous_mode": state["previous_mode"],
        "retrieved_docs": state["retrieved_docs"],
        "quote_step": state["quote_step"],
        "insurance_type": state["insurance_type"],
        "collected_data": state["collected_data"],
        "edit_target": state["edit_target"],
        "validation_errors": state["validation_errors"],
        "quote_result": state["quote_result"],
        "quote_accepted": state["quote_accepted"],
    }


def _small_talk_response(message: str) -> str | None:
    lowered = message.strip().lower()
    if lowered in {"hello", "hi", "hey", "good morning", "good afternoon", "good evening"}:
        return (
            "Hello. I can help with ShieldBase insurance questions or quotes for auto, home, and life insurance."
        )
    if lowered in {"thanks", "thank you", "thank you!", "thanks!"}:
        return "You're welcome. If you want, I can help with a quote or explain ShieldBase coverage."
    if lowered in {"bye", "goodbye", "see you"}:
        return "Goodbye. Come back anytime if you want help with ShieldBase insurance."
    return None


def _small_talk_direct_response(state: GraphState, session_id: str, message: str) -> ChatResponse | None:
    reply = _small_talk_response(message)
    if reply is None:
        return None
    if state["quote_step"] != "idle":
        reply = (
            f"{reply}\n\nBy the way, I've saved your progress on your current quote. "
            "Say 'continue my quote' whenever you're ready to pick up where we left off."
        )
    return _persist_direct_response(
        state,
        session_id,
        message,
        {
            "mode": "conversational",
            "previous_mode": state["mode"],
            "retrieved_docs": [],
            "messages": [AIMessage(content=reply)],
        },
        "Small talk response",
    )


def _persist_direct_response(
    state: GraphState,
    session_id: str,
    message: str,
    updates: dict[str, object],
    log_label: str,
) -> ChatResponse:
    ai_messages = [item for item in updates.get("messages", []) if isinstance(item, AIMessage)]
    reply = "\n\n".join(str(item.content) for item in ai_messages) or "No assistant reply was generated."
    updated_state: GraphState = {
        **state,
        **updates,
        "user_input": message,
        "messages": [
            *state["messages"],
            HumanMessage(content=message),
            *ai_messages,
        ],
    }
    _SESSIONS[session_id] = updated_state
    logger.info(
        "%s session=%s mode=%s quote_step=%s insurance_type=%s validation_errors=%d",
        log_label,
        session_id,
        updated_state["mode"],
        updated_state["quote_step"],
        updated_state["insurance_type"],
        len(updated_state["validation_errors"]),
    )
    return ChatResponse(
        session_id=session_id,
        reply=reply,
        mode=updated_state["mode"],
        quote_step=updated_state["quote_step"],
        insurance_type=updated_state["insurance_type"],
        validation_errors=updated_state["validation_errors"],
        quote_result=updated_state["quote_result"],
    )


def _auto_advance_transactional_result(
    prior_state: GraphState,
    session_id: str,
    message: str,
    result: GraphState,
) -> ChatResponse | None:
    if result["quote_step"] == "validate":
        validated = validate_node(result)
        if validated["quote_step"] == "collect_details":
            correction_prompt = collect_details_node({**result, **validated, "user_input": ""})
            return _persist_direct_response(
                prior_state,
                session_id,
                message,
                {
                    **result,
                    **validated,
                    **correction_prompt,
                    "mode": "transactional",
                    "previous_mode": prior_state["mode"],
                },
                "Auto validate response",
            )
        generated = generate_quote_node({**result, **validated})
        return _persist_direct_response(
            prior_state,
            session_id,
            message,
            {
                **result,
                **validated,
                **generated,
                "mode": "transactional",
                "previous_mode": prior_state["mode"],
            },
            "Auto generate response",
        )

    if result["quote_step"] == "generate":
        generated = generate_quote_node(result)
        return _persist_direct_response(
            prior_state,
            session_id,
            message,
            {
                **result,
                **generated,
                "mode": "transactional",
                "previous_mode": prior_state["mode"],
            },
            "Auto generate response",
        )

    return None


@app.get("/health")
def health() -> dict[str, str]:
    logger.info("Health check requested")
    return {"status": "ok"}


@app.get("/")
def demo() -> FileResponse:
    index_path = _FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Demo page not found.")
    logger.info("Serving demo page")
    return FileResponse(index_path)


@app.post("/chat")
def chat(payload: ChatRequest) -> ChatResponse:
    state = _get_session(payload.session_id)
    previous_count = len(state["messages"])
    logger.info(
        "Chat request session=%s previous_messages=%d input=%r",
        payload.session_id,
        previous_count,
        payload.message[:200],
    )
    small_talk = _small_talk_direct_response(state, payload.session_id, payload.message)
    if small_talk is not None:
        return small_talk

    next_state: GraphState = {
        **state,
        "user_input": payload.message,
        "messages": list(state["messages"]),
    }
    try:
        result = cast(GraphState, compiled_graph.invoke(next_state))
    except Exception as exc:  # noqa: BLE001
        logger.exception("Graph invocation failed for session=%s", payload.session_id)
        raise HTTPException(status_code=500, detail=f"Graph invocation failed: {exc}") from exc

    auto_advanced = _auto_advance_transactional_result(state, payload.session_id, payload.message, result)
    if auto_advanced is not None:
        return auto_advanced

    new_messages = list(result["messages"][previous_count:])
    persisted_state: GraphState = {
        **result,
        "messages": [
            *state["messages"],
            HumanMessage(content=payload.message),
            *new_messages,
        ],
    }
    _SESSIONS[payload.session_id] = persisted_state
    logger.info(
        "Chat response session=%s mode=%s quote_step=%s insurance_type=%s validation_errors=%d",
        payload.session_id,
        persisted_state["mode"],
        persisted_state["quote_step"],
        persisted_state["insurance_type"],
        len(persisted_state["validation_errors"]),
    )

    return ChatResponse(
        session_id=payload.session_id,
        reply=_assistant_reply(persisted_state["messages"], previous_count),
        mode=persisted_state["mode"],
        quote_step=persisted_state["quote_step"],
        insurance_type=persisted_state["insurance_type"],
        validation_errors=persisted_state["validation_errors"],
        quote_result=persisted_state["quote_result"],
    )


@app.get("/session/{session_id}")
def get_session(session_id: str) -> dict[str, object]:
    state = _SESSIONS.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    logger.info("Session fetch session=%s", session_id)
    return {"session_id": session_id, "state": _serialize_state(state)}


@app.delete("/session/{session_id}")
def delete_session(session_id: str) -> dict[str, bool]:
    deleted = _SESSIONS.pop(session_id, None) is not None
    logger.info("Session delete session=%s deleted=%s", session_id, deleted)
    return {"deleted": deleted}


def run() -> None:
    import uvicorn

    settings = get_settings()
    logger.info("Starting demo app on %s:%s", settings.app_host, settings.app_port)
    uvicorn.run(
        "backend.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )


if __name__ == "__main__":
    run()
