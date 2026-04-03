"""Generate deterministic quotes from validated transactional data."""

import logging

from langchain_core.messages import AIMessage
from pydantic import ValidationError

from backend.graph.state import GraphState, InsuranceType
from backend.quote.calculator import calculate_auto, calculate_home, calculate_life
from backend.quote.schemas import AutoQuoteData, HomeQuoteData, LifeQuoteData

logger = logging.getLogger(__name__)

QuoteSchema = type[AutoQuoteData] | type[HomeQuoteData] | type[LifeQuoteData]

_SCHEMAS: dict[InsuranceType, QuoteSchema] = {
    "auto": AutoQuoteData,
    "home": HomeQuoteData,
    "life": LifeQuoteData,
}

_CALCULATORS = {
    "auto": calculate_auto,
    "home": calculate_home,
    "life": calculate_life,
}


def _quote_message(insurance_type: InsuranceType, annual_premium: float) -> str:
    monthly_premium = round(annual_premium / 12, 2)
    return (
        f"Here is your {insurance_type} insurance quote.\n\n"
        f"Annual premium: ${annual_premium:,.2f} USD\n"
        f"Estimated monthly premium: ${monthly_premium:,.2f} USD\n\n"
        "Reply with accept, adjust, or restart."
    )


def generate_quote_node(state: GraphState) -> dict:
    """Apply the pricing formula and present the computed quote."""
    insurance_type = state.get("insurance_type")
    if insurance_type is None:
        logger.warning("generate_quote_node called without insurance_type")
        return {
            "quote_step": "select_product",
            "quote_result": None,
            "edit_target": None,
            "messages": [
                AIMessage(
                    content=(
                        "I can't generate a quote until you've selected a product. "
                        "Would you like auto, home, or life insurance?"
                    )
                )
            ],
        }

    try:
        validated = _SCHEMAS[insurance_type].model_validate(state.get("collected_data", {}))
    except ValidationError as exc:
        errors = [f"{error['loc'][0]}: {error['msg']}" for error in exc.errors()]
        logger.info("generate_quote_node: refusing invalid data for %s", insurance_type)
        return {
            "quote_step": "collect_details",
            "edit_target": None,
            "validation_errors": errors,
            "quote_result": None,
            "messages": [
                AIMessage(
                    content=(
                        "I still need a few corrected details before I can generate your quote."
                    )
                )
            ],
        }

    annual_premium = _CALCULATORS[insurance_type](validated)
    quote_result: dict[str, object] = {
        "insurance_type": insurance_type,
        "annual_premium": annual_premium,
        "monthly_premium": round(annual_premium / 12, 2),
        "currency": "USD",
        "details": validated.model_dump(),
    }

    return {
        "collected_data": validated.model_dump(),
        "edit_target": None,
        "quote_accepted": None,
        "validation_errors": [],
        "quote_result": quote_result,
        "quote_step": "confirm",
        "messages": [AIMessage(content=_quote_message(insurance_type, annual_premium))],
    }
