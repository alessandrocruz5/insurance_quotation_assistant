"""Defensive conversational RAG node for grounded KB answers."""

import logging
from typing import cast

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from backend.graph.state import GraphState
from backend.llm.client import get_rag_llm
from backend.rag.retriever import retrieve, retrieve_lexical

logger = logging.getLogger(__name__)

_RAG_SYSTEM_PROMPT = """\
You are ShieldBase's helpful insurance assistant. Answer the user's question
using ONLY the information provided in the Knowledge Base Context below.

Rules:
  - If the question is not about ShieldBase insurance products or services,
    politely decline and explain what topics you can help with.
  - If the context does not contain enough information to fully answer the
    question, say so honestly rather than guessing.
  - Use the recent conversation only to resolve references like "that",
    "those", "more details", or "the tiers". Do not contradict the KB context.
  - Keep responses clear, accurate, and concise.

Recent Conversation:
{conversation}

Knowledge Base Context:
{context}"""

_CONTEXT_SEPARATOR = "\n\n---\n\n"
_NO_CONTEXT_PLACEHOLDER = "No relevant information found in the knowledge base."
_LLM_ERROR_RESPONSE = (
    "I'm having trouble accessing my knowledge base right now. "
    "Please try again in a moment."
)
_EMPTY_INPUT_RESPONSE = (
    "Please ask a question about ShieldBase insurance products, coverage, claims, "
    "or pricing tiers so I can help."
)
_EMPTY_LLM_RESPONSE = (
    "I couldn't generate a reliable answer from the knowledge base just now. "
    "Please rephrase your question and try again."
)
_SMALL_TALK_RESPONSES = {
    "hello": "Hello. I can help with ShieldBase insurance questions or quotes for auto, home, and life insurance.",
    "hi": "Hello. I can help with ShieldBase insurance questions or quotes for auto, home, and life insurance.",
    "hey": "Hello. I can help with ShieldBase insurance questions or quotes for auto, home, and life insurance.",
    "good morning": "Hello. I can help with ShieldBase insurance questions or quotes for auto, home, and life insurance.",
    "good afternoon": "Hello. I can help with ShieldBase insurance questions or quotes for auto, home, and life insurance.",
    "good evening": "Hello. I can help with ShieldBase insurance questions or quotes for auto, home, and life insurance.",
    "thanks": "You're welcome. If you want, I can help with a quote or explain ShieldBase coverage.",
    "thank you": "You're welcome. If you want, I can help with a quote or explain ShieldBase coverage.",
    "bye": "Goodbye. Come back anytime if you want help with ShieldBase insurance.",
    "goodbye": "Goodbye. Come back anytime if you want help with ShieldBase insurance.",
    "see you": "Goodbye. Come back anytime if you want help with ShieldBase insurance.",
}
_DETERMINISTIC_PRODUCT_OVERVIEW_QUESTIONS = {
    "what are your insurance types",
    "what insurance types",
}
_PRODUCT_AVAILABILITY: dict[str, str] = {
    "auto": "Yes. ShieldBase offers auto insurance.",
    "home": "Yes. ShieldBase offers home insurance for homeowners, condo owners, and renters.",
    "life": "Yes. ShieldBase offers life insurance as term life coverage.",
}


def _coerce_user_input(user_input: object) -> str:
    """Return a stripped string without raising on malformed state."""
    if not isinstance(user_input, str):
        return ""
    return user_input.strip()


def _coerce_retrieved_docs(retrieved_docs: object) -> list[str]:
    """Return only non-empty string chunks from the incoming state."""
    if not isinstance(retrieved_docs, list):
        return []
    docs = [doc.strip() for doc in retrieved_docs if isinstance(doc, str) and doc.strip()]
    return docs


def _recent_conversation(messages: object, limit: int = 4) -> str:
    if not isinstance(messages, list):
        return ""
    valid_messages = [message for message in messages if isinstance(message, (HumanMessage, AIMessage))]
    recent = valid_messages[-limit:]
    lines: list[str] = []
    for message in recent:
        role = "User" if isinstance(message, HumanMessage) else "Assistant"
        lines.append(f"{role}: {message.content}")
    return "\n".join(lines)


def _contextual_query(user_input: str, messages: object) -> str:
    conversation = _recent_conversation(messages, limit=2)
    if not conversation:
        return user_input
    lowered = user_input.lower()
    follow_up_markers = (
        "more details",
        "more detail",
        "what about",
        "the tiers",
        "those tiers",
        "their tiers",
        "the coverage",
        "that",
        "those",
        "it",
    )
    if any(marker in lowered for marker in follow_up_markers):
        return f"{conversation}\nCurrent user question: {user_input}"
    return user_input


def _product_availability_answer(user_input: str) -> str | None:
    lowered = user_input.lower()
    if "insurance" not in lowered:
        return None
    if not any(phrase in lowered for phrase in ("do you have", "do you offer", "offer", "have")):
        return None
    for product, answer in _PRODUCT_AVAILABILITY.items():
        if product in lowered:
            return answer
    return None


def _format_context(docs: list[str]) -> str:
    """Join retrieved chunks into a single context string."""
    return _CONTEXT_SEPARATOR.join(docs) if docs else _NO_CONTEXT_PLACEHOLDER


def _get_context_docs(state: GraphState, user_input: str) -> list[str]:
    """Use provided docs when available, otherwise retrieve defensively."""
    existing_docs = _coerce_retrieved_docs(state.get("retrieved_docs", []))
    if existing_docs:
        return existing_docs

    retrieval_query = _contextual_query(user_input, state.get("messages", []))

    try:
        lexical_docs = retrieve_lexical(retrieval_query)
        if lexical_docs:
            return lexical_docs
    except Exception as exc:  # noqa: BLE001
        logger.warning("Lexical retrieval failed: %s", exc)

    try:
        return retrieve(retrieval_query)
    except Exception as exc:  # noqa: BLE001
        logger.error("RAG retrieval failed: %s", exc)
        return []


def _deterministic_answer(user_input: str, docs: list[str]) -> str:
    if not docs:
        return (
            "I couldn't find enough information in the ShieldBase knowledge base to answer that. "
            "Try asking about auto, home, or life coverage, claims, or pricing tiers."
        )
    excerpt = " ".join(doc.replace("\n", " ").strip() for doc in docs[:2])
    compact = " ".join(excerpt.split())
    clipped = compact[:500].rsplit(" ", 1)[0].strip() if len(compact) > 500 else compact
    return (
        f"Here’s a direct summary from the ShieldBase knowledge base for \"{user_input}\": "
        f"{clipped}"
    )


def _extract_answer_content(response: object) -> str | None:
    """Return non-empty text content from the LLM response when possible."""
    content = getattr(response, "content", None)
    if isinstance(content, str):
        normalized = content.strip()
        return normalized or None
    if isinstance(content, list):
        parts = [
            part.get("text", "").strip()
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        combined = " ".join(part for part in parts if part)
        return combined or None
    return None


def rag_node(state: GraphState) -> dict:
    """Retrieve context and generate a grounded conversational response safely."""
    user_input = _coerce_user_input(state.get("user_input", ""))
    if not user_input:
        return {
            "retrieved_docs": _coerce_retrieved_docs(state.get("retrieved_docs", [])),
            "messages": [AIMessage(content=_EMPTY_INPUT_RESPONSE)],
        }
    lowered = user_input.lower()
    if lowered in _SMALL_TALK_RESPONSES:
        return {
            "retrieved_docs": [],
            "messages": [AIMessage(content=_SMALL_TALK_RESPONSES[lowered])],
        }
    if lowered in _DETERMINISTIC_PRODUCT_OVERVIEW_QUESTIONS:
        return {
            "retrieved_docs": [],
            "messages": [
                AIMessage(
                    content=(
                        "ShieldBase offers three insurance products: auto insurance, "
                        "home insurance, and life insurance."
                    )
                )
            ],
        }
    product_availability = _product_availability_answer(user_input)
    if product_availability is not None:
        return {
            "retrieved_docs": [],
            "messages": [AIMessage(content=product_availability)],
        }

    docs = _get_context_docs(state, user_input)
    context = _format_context(docs)
    conversation = _recent_conversation(state.get("messages", []))
    system_content = _RAG_SYSTEM_PROMPT.format(
        conversation=conversation or "No recent conversation.",
        context=context,
    )

    llm = get_rag_llm()
    try:
        response = llm.invoke([
            SystemMessage(content=system_content),
            HumanMessage(content=user_input),
        ])
        answer = _extract_answer_content(response) or _EMPTY_LLM_RESPONSE
    except Exception as exc:  # noqa: BLE001
        logger.error("RAG LLM call failed: %s", exc)
        answer = _deterministic_answer(user_input, docs)

    logger.debug("rag_node: retrieved %d chunks, response length %d", len(docs), len(answer))
    return {
        "retrieved_docs": cast(list[str], docs),
        "messages": [AIMessage(content=answer)],
    }
