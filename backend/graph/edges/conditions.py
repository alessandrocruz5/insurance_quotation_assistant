"""Conditional edge functions for the ShieldBase LangGraph state machine."""

import logging
from typing import Literal

from backend.graph.state import GraphState

logger = logging.getLogger(__name__)

_VALID_QUOTE_STEPS = {
    "idle",
    "select_product",
    "collect_details",
    "validate",
    "generate",
    "confirm",
}


def route_by_mode(
    state: GraphState,
) -> Literal["conversational", "transactional", "graceful_switch"]:
    """Dispatch based on router-selected mode, preserving mid-flow quote state."""
    mode = state.get("mode", "unknown")
    previous_mode = state.get("previous_mode", "")
    quote_step = state.get("quote_step", "idle")

    in_active_quote = quote_step != "idle" and previous_mode == "transactional"
    if mode == "conversational" and in_active_quote:
        return "graceful_switch"
    if mode == "transactional":
        return "transactional"
    if mode not in {"conversational", "unknown"}:
        logger.warning("Unexpected mode %r; defaulting to conversational", mode)
    return "conversational"


def route_quote_step(
    state: GraphState,
) -> Literal[
    "select_product",
    "collect_details",
    "validate",
    "generate",
    "confirm",
]:
    """Dispatch to the correct transactional sub-node based on quote_step."""
    quote_step = state.get("quote_step", "idle")
    if quote_step not in _VALID_QUOTE_STEPS:
        logger.warning("Unexpected quote_step %r; routing to select_product", quote_step)
        return "select_product"
    if quote_step in {"idle", "select_product"}:
        return "select_product"
    if quote_step == "collect_details":
        return "collect_details"
    if quote_step == "validate":
        return "validate"
    if quote_step == "generate":
        return "generate"
    return "confirm"


def route_after_validate(
    state: GraphState,
) -> Literal["collect_details", "generate"]:
    """After validation, re-collect missing fields or proceed to generation."""
    errors = state.get("validation_errors", [])
    return "collect_details" if errors else "generate"


def route_after_confirm(
    state: GraphState,
) -> Literal["end", "collect_details", "router", "confirm"]:
    """Route based on the user's decision after seeing the quote.

    quote_accepted = True  → end (quote accepted)
    quote_accepted = False → end (state already switched to edit mode)
    quote_accepted = None  → router (restart/new quote) or end (reprompt delivered)
    """
    accepted = state.get("quote_accepted")
    if accepted is True:
        return "end"
    if accepted is False:
        return "end"
    if state.get("quote_step") == "idle":
        return "router"
    return "end"
