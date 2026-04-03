"""Router node for defensive intent detection."""

import logging
from typing import Literal, cast

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from backend.graph.state import GraphState
from backend.llm.client import get_llm

logger = logging.getLogger(__name__)

IntentMode = Literal["conversational", "transactional"]
_VALID_MODES = {"conversational", "transactional", "unknown"}
_MAX_CONTEXT_MESSAGES = 4

_CLASSIFY_SYSTEM_PROMPT = """\
You are an intent classifier for the ShieldBase insurance assistant.

Classify the user's latest message as exactly one of:
  transactional — the user wants to get a quote, purchase or compare insurance,
                  provide details for a quote, or continue an active quotation flow.
  conversational — the user is asking an informational question, wants to learn
                   about insurance products, or is having a general conversation.

When the user is mid-quote and their message supplies data (name, age, car year,
address, coverage amount, etc.), classify as transactional.
When the user asks a knowledge question even while mid-quote, classify as conversational.

Respond with exactly one lowercase word: transactional or conversational."""

_SMALL_TALK_MARKERS = {
    "hello",
    "hi",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
    "thanks",
    "thank you",
    "bye",
    "goodbye",
    "see you",
}
_QUOTE_CONTROL_MARKERS = {
    "accept",
    "adjust",
    "restart",
    "continue",
    "continue my quote",
    "continue quote",
    "resume",
    "resume quote",
    "yes",
    "yes please",
}


def _coerce_user_input(user_input: object) -> str:
    """Return a stripped string for classification without raising on bad state."""
    if not isinstance(user_input, str):
        return ""
    return user_input.strip()


def _recent_messages(messages: object) -> list[BaseMessage]:
    """Return the most recent valid messages, discarding malformed entries."""
    if not isinstance(messages, list):
        return []
    valid_messages = [message for message in messages if isinstance(message, BaseMessage)]
    return valid_messages[-_MAX_CONTEXT_MESSAGES:]


def _parse_intent_response(content: object) -> IntentMode | None:
    """Parse the classifier response only when it yields a supported label."""
    if not isinstance(content, str):
        return None
    normalized = content.strip().lower()
    if normalized in {"transactional", "conversational"}:
        return cast(IntentMode, normalized)
    return None


def _heuristic_fallback(user_input: str, messages: list[BaseMessage]) -> IntentMode:
    """Provide a deterministic fallback when the classifier response is unusable."""
    lowered = user_input.lower()
    transactional_markers = {
        "quote",
        "policy",
        "premium",
        "buy",
        "purchase",
        "apply",
        "driver_age",
        "coverage_amount",
        "change",
        "edit",
        "modify",
        "update",
        "switch",
        "adjust",
        "restart",
        "continue",
        "resume",
        "accept",
    }
    conversational_markers = {
        "what",
        "how",
        "why",
        "when",
        "explain",
        "tell me",
        "difference",
        "cover",
        "claims",
    }
    product_markers = {"auto", "home", "life", "insurance", "coverage"}
    has_history = any(isinstance(message, HumanMessage) for message in messages)

    if not user_input:
        return "conversational"
    if lowered in _SMALL_TALK_MARKERS:
        return "conversational"
    if "how much" in lowered or "cost" in lowered:
        return "transactional"
    if any(marker in lowered for marker in conversational_markers):
        return "conversational"
    if any(marker in lowered for marker in transactional_markers):
        return "transactional"
    if any(marker in lowered for marker in product_markers):
        return "transactional"
    if any(char.isdigit() for char in lowered) and has_history:
        return "transactional"
    return "conversational"


def _should_skip_llm(user_input: str, messages: list[BaseMessage], current_mode: str) -> bool:
    lowered = user_input.lower()
    has_history = any(isinstance(message, HumanMessage) for message in messages)
    if not user_input:
        return True
    if lowered in _SMALL_TALK_MARKERS and not has_history:
        return True
    if lowered in _QUOTE_CONTROL_MARKERS:
        return True
    if any(char.isdigit() for char in lowered):
        return True
    obvious_transactional = (
        "quote",
        "policy",
        "premium",
        "buy",
        "purchase",
        "apply",
        "adjust",
        "restart",
        "change",
        "edit",
        "modify",
        "update",
        "switch",
        "continue",
        "resume",
        "accept",
    )
    obvious_conversational = ("what", "how", "why", "when", "explain", "tell me", "difference")
    if any(marker in lowered for marker in obvious_transactional + obvious_conversational):
        return True
    if current_mode == "transactional" and not any(
        marker in lowered for marker in ("what", "how", "why", "when", "explain", "tell me", "?")
    ):
        return True
    if has_history:
        return False
    return False


def _classify_intent(
    user_input: str,
    messages: list[BaseMessage],
    current_mode: str,
) -> IntentMode:
    """Classify intent via LLM, then fall back to deterministic heuristics."""
    clean_input = _coerce_user_input(user_input)
    recent_messages = _recent_messages(messages)
    lowered = clean_input.lower()
    if lowered in _QUOTE_CONTROL_MARKERS:
        return "transactional"
    if _should_skip_llm(clean_input, recent_messages, current_mode):
        if current_mode == "transactional" and clean_input and not any(
            marker in clean_input.lower() for marker in ("what", "how", "why", "when", "explain", "tell me", "?")
        ):
            return "transactional"
        return _heuristic_fallback(clean_input, recent_messages)
    llm = get_llm()
    classify_messages: list[BaseMessage] = [SystemMessage(content=_CLASSIFY_SYSTEM_PROMPT)]
    if recent_messages:
        classify_messages.extend(recent_messages)
    classify_messages.append(HumanMessage(content=clean_input))

    try:
        response = llm.invoke(classify_messages)
        parsed_intent = _parse_intent_response(getattr(response, "content", None))
        if parsed_intent is not None:
            return parsed_intent
        logger.warning(
            "Intent classification returned unsupported content %r; using fallback",
            getattr(response, "content", None),
        )
    except Exception as exc:  # noqa: BLE001 — broad catch is intentional; any LLM error should fall back
        logger.warning("Intent classification failed (%s); using heuristic fallback", exc)
    return _heuristic_fallback(clean_input, recent_messages)


def router_node(state: GraphState) -> dict:
    """Classify user intent via LLM and update mode tracking safely."""
    user_input = _coerce_user_input(state.get("user_input", ""))
    current_mode = state.get("mode", "unknown")
    if current_mode not in _VALID_MODES:
        logger.warning("Unexpected current mode %r; treating as unknown", current_mode)
        current_mode = "unknown"
    messages = _recent_messages(state.get("messages", []))

    new_mode = _classify_intent(user_input, messages, current_mode)

    logger.info(
        "router_node: input=%.60s | %s → %s",
        user_input,
        current_mode,
        new_mode,
    )

    return {
        "mode": new_mode,
        "previous_mode": current_mode,
    }
