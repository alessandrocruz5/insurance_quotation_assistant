"""Handle mid-flow switches from quoting into conversational Q&A."""

import logging

from langchain_core.messages import AIMessage

from backend.graph.state import GraphState
from backend.graph.nodes.rag_node import rag_node

logger = logging.getLogger(__name__)

_RESUME_PROMPT = (
    "By the way, I've saved your progress on your current quote. "
    "Say 'continue my quote' whenever you're ready to pick up where we left off."
)


def graceful_switch_node(state: GraphState) -> dict:
    """Answer the detour question without losing the in-progress quote state."""
    quote_step = state.get("quote_step", "idle")
    logger.info(
        "graceful_switch_node: answering conversational detour at quote step=%s",
        quote_step,
    )
    rag_result = rag_node(state)
    rag_messages = list(rag_result.get("messages", []))
    rag_messages.append(AIMessage(content=_RESUME_PROMPT))

    return {
        "mode": "conversational",
        "retrieved_docs": rag_result.get("retrieved_docs", []),
        "messages": rag_messages,
    }
