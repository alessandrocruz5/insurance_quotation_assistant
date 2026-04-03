"""Validate collected quote data against the product schemas."""

import logging

from pydantic import ValidationError

from backend.graph.state import GraphState, InsuranceType
from backend.quote.schemas import AutoQuoteData, HomeQuoteData, LifeQuoteData

logger = logging.getLogger(__name__)

SchemaMap = dict[InsuranceType, type[AutoQuoteData] | type[HomeQuoteData] | type[LifeQuoteData]]

_SCHEMAS: SchemaMap = {
    "auto": AutoQuoteData,
    "home": HomeQuoteData,
    "life": LifeQuoteData,
}


def _format_validation_errors(exc: ValidationError) -> list[str]:
    messages: list[str] = []
    for error in exc.errors():
        field_name = str(error["loc"][0]) if error["loc"] else "unknown"
        messages.append(f"{field_name}: {error['msg']}")
    return messages


def validate_node(state: GraphState) -> dict:
    """Validate accumulated quote data and normalize successful values."""
    insurance_type = state.get("insurance_type")
    collected = dict(state.get("collected_data", {}))
    if insurance_type is None:
        logger.warning("validate_node called without insurance_type")
        return {
            "validation_errors": ["insurance_type: insurance type is required"],
            "quote_step": "collect_details",
        }

    try:
        validated = _SCHEMAS[insurance_type].model_validate(collected)
    except ValidationError as exc:
        errors = _format_validation_errors(exc)
        logger.info("validate_node: type=%s validation failed: %s", insurance_type, errors)
        return {"validation_errors": errors, "quote_step": "collect_details"}

    normalized = validated.model_dump()
    logger.info("validate_node: type=%s validation passed", insurance_type)
    return {
        "collected_data": normalized,
        "validation_errors": [],
        "quote_step": "generate",
    }
