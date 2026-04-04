"""Collect and re-prompt for transactional quote details defensively."""

import logging
import re
from typing import Callable

from langchain_core.messages import AIMessage

from backend.graph.state import GraphState, InsuranceType

logger = logging.getLogger(__name__)

_RESTART_MARKERS = ("restart", "start over", "reset", "new quote")
_CONTROL_PHRASES = {
    "accept",
    "adjust",
    "change",
    "continue",
    "continue my quote",
    "continue quote",
    "edit",
    "modify",
    "new quote",
    "quote",
    "restart",
    "resume",
    "resume quote",
    "start over",
    "switch",
    "update",
    "yes",
    "yes please",
}

RequiredFieldMap = dict[InsuranceType, list[str]]
_REQUIRED_FIELDS: RequiredFieldMap = {
    "auto": [
        "vehicle_year",
        "vehicle_make",
        "vehicle_model",
        "driver_age",
        "driving_history",
        "coverage_level",
    ],
    "home": ["property_type", "location", "estimated_value", "coverage_level"],
    "life": ["age", "health_status", "coverage_amount", "term_years"],
}

_FIELD_PROMPTS: dict[str, str] = {
    "vehicle_year": "What is the vehicle year?",
    "vehicle_make": "What is the vehicle make?",
    "vehicle_model": "What is the vehicle model?",
    "driver_age": "How old is the primary driver?",
    "driving_history": "What is the driving history: clean, minor, or major?",
    "coverage_level": "Which coverage level do you want: basic, standard, or comprehensive?",
    "property_type": "What type of property is it: house, condo, or apartment?",
    "location": "What is the property location?",
    "estimated_value": "What is the estimated property value in USD?",
    "age": "What is the applicant's age?",
    "health_status": "How would you describe health status: excellent, good, fair, or poor?",
    "coverage_amount": "What coverage amount do you want in USD?",
    "term_years": "How many years should the life policy term be?",
}

_VALUE_PATTERNS: dict[str, tuple[str, ...]] = {
    "driving_history": ("clean", "minor", "major"),
    "coverage_level": ("basic", "standard", "comprehensive"),
    "property_type": ("house", "condo", "apartment"),
    "health_status": ("excellent", "good", "fair", "poor"),
}

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "vehicle_year": ("vehicle year", "car year", "year"),
    "vehicle_make": ("vehicle make", "make"),
    "vehicle_model": ("vehicle model", "model"),
    "driver_age": ("driver age", "driver", "primary driver"),
    "driving_history": ("driving history", "history", "driving record"),
    "coverage_level": ("coverage level", "coverage tier", "tier", "coverage"),
    "property_type": ("property type",),
    "location": ("property location", "location", "address", "city", "state"),
    "estimated_value": ("estimated value", "property value", "home value", "value"),
    "age": ("applicant age", "age"),
    "health_status": ("health status", "health"),
    "coverage_amount": ("coverage amount", "death benefit", "coverage"),
    "term_years": ("term years", "policy term", "term"),
}

_FIELD_LABELS: dict[str, str] = {
    "vehicle_year": "vehicle year",
    "vehicle_make": "vehicle make",
    "vehicle_model": "vehicle model",
    "driver_age": "driver age",
    "driving_history": "driving history",
    "coverage_level": "coverage level",
    "property_type": "property type",
    "location": "location",
    "estimated_value": "estimated value",
    "age": "applicant age",
    "health_status": "health status",
    "coverage_amount": "coverage amount",
    "term_years": "term years",
}


def _clean_text(user_input: object) -> str:
    return user_input.strip() if isinstance(user_input, str) else ""


def _has_value(value: object) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return value is not None


def _extract_first_number(patterns: list[str], text: str) -> int | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _extract_all_numbers(text: str) -> list[int]:
    return [int(match) for match in re.findall(r"\b\d+\b", text)]


def _extract_first_amount(patterns: list[str], text: str) -> float | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1).replace(",", ""))
    return None


def _extract_choice(text: str, field_name: str) -> str | None:
    options_pattern = "|".join(re.escape(option) for option in _VALUE_PATTERNS[field_name])
    explicit_target = re.search(
        rf"\bto\s+({options_pattern})\b(?:\s+\w+){{0,4}}?\s+\bfrom\s+({options_pattern})\b",
        text,
        flags=re.IGNORECASE,
    )
    if explicit_target:
        return explicit_target.group(1).lower()

    matches: list[tuple[int, str]] = []
    for option in _VALUE_PATTERNS[field_name]:
        for match in re.finditer(rf"\b{re.escape(option)}\b", text, flags=re.IGNORECASE):
            matches.append((match.start(), option))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    return matches[-1][1]


def _extract_location(text: str) -> str | None:
    patterns = [
        r"(?:location|city|address)\s*(?:is|=|:)?\s*([A-Za-z0-9 ,.-]+)",
        r"\bin\s+([A-Za-z][A-Za-z0-9 ,.-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .,")
    return None


def _extract_bare_location(text: str) -> str | None:
    cleaned = re.sub(r"\$?[\d,]+(?:\.\d+)?", " ", text)
    removable_terms = (
        "house",
        "condo",
        "apartment",
        "basic",
        "standard",
        "comprehensive",
        "level",
        "coverage",
        "value",
        "estimated",
        "usd",
        "dollars",
        "property",
        "location",
        "city",
        "address",
    )
    for term in removable_terms:
        cleaned = re.sub(rf"\b{re.escape(term)}\b", " ", cleaned, flags=re.IGNORECASE)
    normalized = " ".join(cleaned.replace(".", " ").split(" ,"))
    normalized = " ".join(normalized.replace(",", " ").split()).strip(" ,.")
    if not normalized:
        return None
    if not re.fullmatch(r"[A-Za-z][A-Za-z ,.-]*", normalized):
        return None
    lowered = normalized.lower()
    if lowered in _CONTROL_PHRASES:
        return None
    tokens = re.findall(r"[A-Za-z]+", normalized)
    if not tokens:
        return None
    return normalized


def _extract_make_model_year(text: str) -> dict[str, object]:
    extracted: dict[str, object] = {}
    year = _extract_first_number([r"\b((?:19|20)\d{2})\b"], text)
    if year is not None:
        extracted["vehicle_year"] = year
    compact = re.search(r"\b((?:19|20)\d{2})\s+([A-Za-z-]+)\s+([A-Za-z0-9-]+)", text)
    if compact:
        extracted.setdefault("vehicle_year", int(compact.group(1)))
        extracted.setdefault("vehicle_make", compact.group(2).strip())
        extracted.setdefault("vehicle_model", compact.group(3).strip())
    labelled_patterns = {
        "vehicle_make": r"(?:make)\s*(?:is|=|:)\s*([A-Za-z][A-Za-z-]*)",
        "vehicle_model": r"(?:model)\s*(?:is|=|:)\s*([A-Za-z0-9][A-Za-z0-9 -]*)",
    }
    for field_name, pattern in labelled_patterns.items():
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            extracted[field_name] = match.group(1).strip(" .,")
    return extracted


def _extract_bare_make_model(text: str) -> dict[str, str]:
    normalized = " ".join(text.replace(",", " ").split())
    if not normalized or any(char.isdigit() for char in normalized):
        return {}
    if not re.fullmatch(r"[A-Za-z][A-Za-z -]*", normalized):
        return {}
    lowered = normalized.lower()
    if any(
        term in lowered
        for term in (
            "vehicle",
            "car",
            "year",
            "make",
            "model",
            "driver",
            "coverage",
            *_CONTROL_PHRASES,
        )
    ):
        return {}
    parts = normalized.split()
    if len(parts) < 2:
        return {}
    return {
        "vehicle_make": parts[0],
        "vehicle_model": " ".join(parts[1:]),
    }


def _extract_auto_details(text: str, current_data: dict[str, object] | None = None) -> dict[str, object]:
    current_data = current_data or {}
    details = _extract_make_model_year(text)
    if not details:
        details.update(_extract_bare_make_model(text))
    driver_age = _extract_first_number(
        [r"driver age\s*(?:is|=|:)?\s*(\d+)", r"\b(\d+)\s*years old\b"],
        text,
    )
    if driver_age is not None:
        details["driver_age"] = driver_age
    for field_name in ("driving_history", "coverage_level"):
        value = _extract_choice(text, field_name)
        if value is not None:
            details[field_name] = value

    compact_numbers = _extract_all_numbers(text)
    if "vehicle_year" not in details and not _has_value(current_data.get("vehicle_year")):
        for candidate in compact_numbers:
            if 1900 <= candidate <= 2100:
                details["vehicle_year"] = candidate
                break
    if "driver_age" not in details and not _has_value(current_data.get("driver_age")):
        for candidate in compact_numbers:
            if 16 <= candidate <= 100 and candidate != details.get("vehicle_year"):
                details["driver_age"] = candidate
                break

    stripped = re.sub(r"\b((?:19|20)\d{2})\b", " ", text)
    stripped = re.sub(r"\b\d+\b", " ", stripped)
    stripped = " ".join(stripped.split())
    bare_make_model = _extract_bare_make_model(stripped)
    if "vehicle_make" not in details and not _has_value(current_data.get("vehicle_make")):
        if bare_make_model.get("vehicle_make"):
            details["vehicle_make"] = bare_make_model["vehicle_make"]
    if "vehicle_model" not in details and not _has_value(current_data.get("vehicle_model")):
        if bare_make_model.get("vehicle_model"):
            details["vehicle_model"] = bare_make_model["vehicle_model"]
    return details


def _extract_home_details(text: str, current_data: dict[str, object] | None = None) -> dict[str, object]:
    current_data = current_data or {}
    details: dict[str, object] = {}
    for field_name in ("property_type", "coverage_level"):
        value = _extract_choice(text, field_name)
        if value is not None:
            details[field_name] = value
    location = _extract_location(text)
    if location is None:
        location = _extract_bare_location(text)
    if location is not None:
        details["location"] = location
    estimated_value = _extract_first_amount(
        [r"(?:estimated value|value)\s*(?:is|=|:)?\s*\$?([\d,]+(?:\.\d+)?)", r"\$([\d,]+(?:\.\d+)?)"],
        text,
    )
    if estimated_value is not None:
        details["estimated_value"] = estimated_value

    if "estimated_value" not in details and not _has_value(current_data.get("estimated_value")):
        for candidate in _extract_all_numbers(text):
            if candidate >= 10000:
                details["estimated_value"] = float(candidate)
                break
    return details


def _extract_life_details(text: str, current_data: dict[str, object] | None = None) -> dict[str, object]:
    current_data = current_data or {}
    if text.strip().lower() in _CONTROL_PHRASES:
        return {}
    details: dict[str, object] = {}
    age = _extract_first_number([r"(?:age)\s*(?:is|=|:)?\s*(\d+)", r"\b(\d+)\s*years old\b"], text)
    if age is not None:
        details["age"] = age
    for field_name in ("health_status",):
        value = _extract_choice(text, field_name)
        if value is not None:
            details[field_name] = value
    coverage_amount = _extract_first_amount(
        [r"(?:coverage amount|coverage)\s*(?:is|=|:)?\s*\$?([\d,]+(?:\.\d+)?)", r"\$([\d,]+(?:\.\d+)?)"],
        text,
    )
    if coverage_amount is not None:
        details["coverage_amount"] = coverage_amount
    term_years = _extract_first_number(
        [r"(?:term|term years)\s*(?:is|=|:)?\s*(\d+)", r"\b(\d+)\s*years?\b"],
        text,
    )
    if term_years is not None:
        details["term_years"] = term_years

    compact_numbers = _extract_all_numbers(text)
    if "age" not in details and not _has_value(current_data.get("age")) and compact_numbers:
        candidate_age = compact_numbers[0]
        if 18 <= candidate_age <= 80:
            details["age"] = candidate_age
    age_known = _has_value(current_data.get("age")) or "age" in details
    min_count = 1 if age_known else 2
    if "term_years" not in details and not _has_value(current_data.get("term_years")) and len(compact_numbers) >= min_count:
        candidate_term = compact_numbers[-1]
        if 1 <= candidate_term <= 30:
            details["term_years"] = candidate_term
    return details


def _extract_details(
    insurance_type: InsuranceType,
    user_input: str,
    current_data: dict[str, object] | None = None,
) -> dict[str, object]:
    extractors: dict[InsuranceType, Callable[[str, dict[str, object] | None], dict[str, object]]] = {
        "auto": _extract_auto_details,
        "home": _extract_home_details,
        "life": _extract_life_details,
    }
    return extractors[insurance_type](user_input, current_data)


def _requested_edit_fields(insurance_type: InsuranceType, user_input: str) -> list[str]:
    lowered = user_input.lower()
    requested_fields: list[str] = []
    for field_name in _REQUIRED_FIELDS[insurance_type]:
        aliases = _FIELD_ALIASES.get(field_name, ())
        if any(alias in lowered for alias in aliases):
            requested_fields.append(field_name)
    if requested_fields:
        return requested_fields

    # Allow value-only edit requests like "change from standard to comprehensive"
    # to resolve to a single enum-backed field when the target is unambiguous.
    inferred_fields = [
        field_name
        for field_name in _REQUIRED_FIELDS[insurance_type]
        if field_name in _VALUE_PATTERNS and _extract_choice(user_input, field_name) is not None
    ]
    if len(inferred_fields) == 1:
        return inferred_fields
    return requested_fields


def _invalid_fields(validation_errors: object) -> list[str]:
    if not isinstance(validation_errors, list):
        return []
    fields: list[str] = []
    for error in validation_errors:
        if isinstance(error, str) and ":" in error:
            fields.append(error.split(":", maxsplit=1)[0].strip())
    return fields


def _missing_fields(insurance_type: InsuranceType, collected_data: dict[str, object]) -> list[str]:
    return [
        field_name
        for field_name in _REQUIRED_FIELDS[insurance_type]
        if not _has_value(collected_data.get(field_name))
    ]


def _prompt_for_fields(insurance_type: InsuranceType, fields: list[str], corrected: bool) -> str:
    product_label = insurance_type.capitalize()
    next_field = fields[0]
    intro = (
        f"I still need a corrected {product_label} quote detail."
        if corrected
        else f"Let's continue your {insurance_type} quote."
    )
    return f"{intro} {_FIELD_PROMPTS[next_field]}"


def _edit_mode_prompt(insurance_type: InsuranceType) -> str:
    examples = {
        "auto": "coverage level or driver age",
        "home": "coverage level or estimated value",
        "life": "coverage amount or term years",
    }
    return (
        f"Let's continue your {insurance_type} quote. "
        f"Tell me which detail you want to change, such as {examples[insurance_type]}."
    )


def _field_value_prompt(field_name: str) -> str:
    return _FIELD_PROMPTS[field_name]


def _multi_edit_prompt(insurance_type: InsuranceType, requested_fields: list[str]) -> str:
    labels = ", ".join(_FIELD_LABELS[field_name] for field_name in requested_fields)
    return (
        f"Let's do one {insurance_type} quote change at a time. "
        f"Tell me just one detail to update first: {labels}."
    )


def _extract_target_value(
    insurance_type: InsuranceType,
    field_name: str,
    user_input: str,
    current_data: dict[str, object],
) -> object | None:
    extracted = _extract_details(insurance_type, user_input, current_data)
    return extracted.get(field_name)


def collect_details_node(state: GraphState) -> dict:
    """Prompt for and accumulate product-specific quote details."""
    insurance_type = state.get("insurance_type")
    if insurance_type is None:
        logger.warning("collect_details_node called without insurance_type")
        return {
            "quote_step": "select_product",
            "messages": [
                AIMessage(
                    content=(
                        "I need to know which type of insurance you want first: "
                        "auto, home, or life."
                    )
                )
            ],
        }

    user_input = _clean_text(state.get("user_input", ""))
    lowered_input = user_input.lower()
    if any(marker in lowered_input for marker in _RESTART_MARKERS):
        return {
            "quote_step": "idle",
            "insurance_type": None,
            "collected_data": {},
            "validation_errors": [],
            "quote_result": None,
            "quote_accepted": None,
            "messages": [
                AIMessage(
                    content=(
                        "Okay. I've cleared the current quote. "
                        "Would you like an auto, home, or life insurance quote?"
                    )
                )
            ],
        }
    current_data = dict(state.get("collected_data", {}))
    in_adjust_mode = state.get("quote_accepted") is False
    edit_target = state.get("edit_target")

    if (in_adjust_mode or edit_target is not None) and user_input:
        requested_fields = _requested_edit_fields(insurance_type, user_input)
        if edit_target is None:
            if len(requested_fields) > 1:
                return {
                    "collected_data": current_data,
                    "edit_target": None,
                    "quote_step": "collect_details",
                    "validation_errors": [],
                    "messages": [AIMessage(content=_multi_edit_prompt(insurance_type, requested_fields))],
                }
            if len(requested_fields) == 1:
                target_field = requested_fields[0]
                return {
                    "collected_data": current_data,
                    "edit_target": target_field,
                    "quote_step": "collect_details",
                    "validation_errors": [],
                    "messages": [AIMessage(content=_field_value_prompt(target_field))],
                }
            return {
                "collected_data": current_data,
                "edit_target": None,
                "quote_step": "collect_details",
                "validation_errors": [],
                "messages": [AIMessage(content=_edit_mode_prompt(insurance_type))],
            }

        target_value = _extract_target_value(insurance_type, edit_target, user_input, current_data)
        if target_value is None:
            return {
                "collected_data": current_data,
                "edit_target": edit_target,
                "quote_step": "collect_details",
                "validation_errors": [],
                "messages": [AIMessage(content=_field_value_prompt(edit_target))],
            }

        merged_data = {**current_data, edit_target: target_value}
        return {
            "collected_data": merged_data,
            "edit_target": None,
            "quote_accepted": None,
            "quote_step": "validate",
            "validation_errors": [],
            "messages": [
                AIMessage(
                    content=(
                        f"Thanks. I updated the {_FIELD_LABELS[edit_target]} for your {insurance_type} quote. "
                        "I'll validate it now."
                    )
                )
            ],
        }

    extracted = _extract_details(insurance_type, user_input, current_data) if user_input else {}
    merged_data = {**current_data, **extracted}
    invalid_fields = _invalid_fields(state.get("validation_errors", []))
    missing_fields = _missing_fields(insurance_type, merged_data)
    needs_correction = [field_name for field_name in invalid_fields if field_name not in extracted]
    pending_fields = needs_correction or missing_fields

    logger.info(
        "collect_details_node: type=%s extracted=%s pending=%s edit_target=%s",
        insurance_type,
        sorted(extracted.keys()),
        pending_fields,
        edit_target,
    )

    if pending_fields:
        return {
            "collected_data": merged_data,
            "edit_target": None,
            "quote_step": "collect_details",
            "validation_errors": [],
            "messages": [
                AIMessage(content=_prompt_for_fields(insurance_type, pending_fields, bool(invalid_fields)))
            ],
        }

    return {
        "collected_data": merged_data,
        "edit_target": None,
        "quote_step": "validate",
        "validation_errors": [],
        "messages": [
            AIMessage(
                content=(
                    f"Thanks. I have the details needed for your {insurance_type} quote. "
                    "I'll validate them now."
                )
            )
        ],
    }
