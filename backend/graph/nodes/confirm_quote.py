"""Handle quote acceptance, adjustment, or restart decisions."""

import logging

from langchain_core.messages import AIMessage

from backend.graph.nodes.collect_details import _FIELD_PROMPTS, _REQUIRED_FIELDS
from backend.graph.state import GraphState, InsuranceType

logger = logging.getLogger(__name__)

_ACCEPT_MARKERS = ("accept", "yes", "confirm", "proceed", "sounds good")
_ADJUST_MARKERS = ("adjust", "change", "edit", "modify", "update")
_RESTART_MARKERS = ("restart", "start over", "reset", "new quote")
_PRODUCT_KEYWORDS: dict[str, InsuranceType] = {
    "auto": "auto",
    "car": "auto",
    "vehicle": "auto",
    "home": "home",
    "house": "home",
    "property": "home",
    "life": "life",
}


def _decision(user_input: object) -> str:
    lowered = user_input.strip().lower() if isinstance(user_input, str) else ""
    for marker in _RESTART_MARKERS:
        if marker in lowered:
            return "restart"
    for marker in _ADJUST_MARKERS:
        if marker in lowered:
            return "adjust"
    for marker in _ACCEPT_MARKERS:
        if marker in lowered:
            return "accept"
    return "unknown"


def _requested_product(user_input: object) -> InsuranceType | None:
    lowered = user_input.strip().lower() if isinstance(user_input, str) else ""
    for keyword, insurance_type in _PRODUCT_KEYWORDS.items():
        if keyword in lowered:
            return insurance_type
    return None


def confirm_quote_node(state: GraphState) -> dict:
    """Present the quote summary and record the user's decision."""
    quote = state.get("quote_result") or {}
    if not quote:
        logger.warning("confirm_quote_node called without quote_result")
        return {
            "quote_accepted": None,
            "quote_step": "idle",
            "insurance_type": None,
            "collected_data": {},
            "edit_target": None,
            "messages": [
                AIMessage(
                    content=(
                        "I don't have a quote ready to confirm yet. "
                        "Let's start over with the product you want to quote."
                    )
                )
            ],
        }

    premium = quote.get("annual_premium", "N/A")
    insurance_type = quote.get("insurance_type", "unknown")
    decision = _decision(state.get("user_input", ""))
    logger.info("confirm_quote_node: decision=%s", decision)

    if decision == "accept":
        return {
            "quote_accepted": True,
            "quote_step": "idle",
            "insurance_type": None,
            "collected_data": {},
            "edit_target": None,
            "validation_errors": [],
            "quote_result": None,
            "messages": [
                AIMessage(
                    content=(
                        f"Your {insurance_type} insurance quote of ${premium}/year "
                        "has been accepted. Thank you for choosing ShieldBase."
                    )
                )
            ],
        }

    if decision == "adjust":
        return {
            "quote_accepted": False,
            "edit_target": None,
            "quote_step": "collect_details",
            "validation_errors": [],
            "quote_result": None,
            "messages": [
                AIMessage(
                    content=(
                        "No problem. I've kept your previous answers. "
                        "Tell me which detail you want to change."
                    )
                )
            ],
        }

    if decision == "restart":
        return {
            "quote_accepted": None,
            "quote_step": "idle",
            "insurance_type": None,
            "collected_data": {},
            "edit_target": None,
            "validation_errors": [],
            "quote_result": None,
            "messages": [
                AIMessage(
                    content=(
                        "Okay. I've cleared the current quote. "
                        "Would you like an auto, home, or life insurance quote?"
                    )
                )
            ],
        }

    requested_product = _requested_product(state.get("user_input", ""))
    if requested_product is not None:
        first_prompt = _FIELD_PROMPTS[_REQUIRED_FIELDS[requested_product][0]]
        return {
            "quote_accepted": None,
            "quote_step": "collect_details",
            "insurance_type": requested_product,
            "collected_data": {},
            "edit_target": None,
            "validation_errors": [],
            "quote_result": None,
            "messages": [
                AIMessage(
                    content=(
                        f"Great choice! Let's get you a quote for "
                        f"{requested_product} insurance. {first_prompt}"
                    )
                )
            ],
        }

    return {
        "quote_accepted": None,
        "quote_step": "confirm",
        "messages": [
            AIMessage(
                content=(
                    "Please reply with accept, adjust, or restart so I know how to proceed."
                )
            )
        ],
    }
