"""Identify or prompt for the requested insurance product."""

import logging

from langchain_core.messages import AIMessage

from backend.graph.nodes.collect_details import _FIELD_PROMPTS, _REQUIRED_FIELDS
from backend.graph.state import GraphState, InsuranceType

logger = logging.getLogger(__name__)

_PRODUCT_PROMPT = (
    "Welcome to ShieldBase! I can help you get a quote for:\n"
    "  • Auto insurance\n"
    "  • Home insurance\n"
    "  • Life insurance\n\n"
    "Which type of insurance are you interested in?"
)

# Simple keyword → product mapping (Phase 2 stub; Phase 4 uses LLM extraction)
_PRODUCT_KEYWORDS: dict[str, InsuranceType] = {
    "auto": "auto",
    "car": "auto",
    "vehicle": "auto",
    "home": "home",
    "house": "home",
    "property": "home",
    "life": "life",
}


def _extract_insurance_type(user_input: str) -> InsuranceType | None:
    """Return the insurance type keyword found in user_input, or None."""
    lowered = user_input.strip().lower() if isinstance(user_input, str) else ""
    for kw, product in _PRODUCT_KEYWORDS.items():
        if kw in lowered:
            return product
    return None


def select_product_node(state: GraphState) -> dict:
    """Identify which insurance product the user wants.

    If the type can be determined from the current input, advance to
    collect_details.  Otherwise re-prompt.
    """
    user_input = state.get("user_input", "")
    insurance_type = state.get("insurance_type") or _extract_insurance_type(user_input)

    if insurance_type:
        first_prompt = _FIELD_PROMPTS[_REQUIRED_FIELDS[insurance_type][0]]
        logger.info("select_product_node: product=%s detected", insurance_type)
        return {
            "insurance_type": insurance_type,
            "edit_target": None,
            "quote_step": "collect_details",
            "messages": [
                AIMessage(
                    content=(
                        f"Great choice! Let's get you a quote for "
                        f"{insurance_type} insurance. {first_prompt}"
                    )
                )
            ],
        }

    logger.debug("select_product_node: product not yet identified, re-prompting")
    return {
        "quote_step": "select_product",
        "messages": [AIMessage(content=_PRODUCT_PROMPT)],
    }
