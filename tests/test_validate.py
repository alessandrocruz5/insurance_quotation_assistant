"""Validation tests for transactional quote schemas and node behavior."""

import pytest

from backend.graph.nodes.validate import validate_node
from backend.graph.state import GraphState


def _base_state(**overrides: object) -> GraphState:
    state: GraphState = {
        "messages": [],
        "user_input": "",
        "mode": "transactional",
        "previous_mode": "",
        "retrieved_docs": [],
        "quote_step": "validate",
        "insurance_type": None,
        "collected_data": {},
        "validation_errors": [],
        "quote_result": None,
        "quote_accepted": None,
    }
    state.update(overrides)
    return state


@pytest.mark.parametrize(
    ("insurance_type", "payload"),
    [
        (
            "auto",
            {
                "vehicle_year": "2020",
                "vehicle_make": "Toyota",
                "vehicle_model": "Corolla",
                "driver_age": "31",
                "driving_history": "clean",
                "coverage_level": "standard",
            },
        ),
        (
            "home",
            {
                "property_type": "house",
                "location": "Austin, TX",
                "estimated_value": "450000",
                "coverage_level": "comprehensive",
            },
        ),
        (
            "life",
            {
                "age": "42",
                "health_status": "good",
                "coverage_amount": "500000",
                "term_years": "20",
            },
        ),
    ],
)
def test_validate_node_accepts_valid_payloads(
    insurance_type: str,
    payload: dict[str, str],
) -> None:
    result = validate_node(_base_state(insurance_type=insurance_type, collected_data=payload))

    assert result["validation_errors"] == []
    assert result["quote_step"] == "generate"
    assert isinstance(result["collected_data"], dict)


@pytest.mark.parametrize(
    ("field_name", "payload"),
    [
        (
            "vehicle_year",
            {
                "vehicle_year": 1899,
                "vehicle_make": "Toyota",
                "vehicle_model": "Corolla",
                "driver_age": 31,
                "driving_history": "clean",
                "coverage_level": "standard",
            },
        ),
        (
            "driver_age",
            {
                "vehicle_year": 2020,
                "vehicle_make": "Toyota",
                "vehicle_model": "Corolla",
                "driver_age": 15,
                "driving_history": "clean",
                "coverage_level": "standard",
            },
        ),
        (
            "driving_history",
            {
                "vehicle_year": 2020,
                "vehicle_make": "Toyota",
                "vehicle_model": "Corolla",
                "driver_age": 31,
                "driving_history": "wrecked",
                "coverage_level": "standard",
            },
        ),
    ],
)
def test_validate_node_rejects_invalid_auto_fields(
    field_name: str,
    payload: dict[str, object],
) -> None:
    result = validate_node(_base_state(insurance_type="auto", collected_data=payload))

    assert result["quote_step"] == "collect_details"
    assert any(error.startswith(f"{field_name}:") for error in result["validation_errors"])


@pytest.mark.parametrize(
    ("field_name", "payload"),
    [
        (
            "property_type",
            {
                "property_type": "villa",
                "location": "Austin, TX",
                "estimated_value": 450000,
                "coverage_level": "standard",
            },
        ),
        (
            "location",
            {
                "property_type": "house",
                "location": "   ",
                "estimated_value": 450000,
                "coverage_level": "standard",
            },
        ),
        (
            "estimated_value",
            {
                "property_type": "house",
                "location": "Austin, TX",
                "estimated_value": 0,
                "coverage_level": "standard",
            },
        ),
    ],
)
def test_validate_node_rejects_invalid_home_fields(
    field_name: str,
    payload: dict[str, object],
) -> None:
    result = validate_node(_base_state(insurance_type="home", collected_data=payload))

    assert result["quote_step"] == "collect_details"
    assert any(error.startswith(f"{field_name}:") for error in result["validation_errors"])


@pytest.mark.parametrize(
    ("field_name", "payload"),
    [
        (
            "age",
            {
                "age": 17,
                "health_status": "good",
                "coverage_amount": 500000,
                "term_years": 20,
            },
        ),
        (
            "coverage_amount",
            {
                "age": 42,
                "health_status": "good",
                "coverage_amount": -10,
                "term_years": 20,
            },
        ),
        (
            "term_years",
            {
                "age": 42,
                "health_status": "good",
                "coverage_amount": 500000,
                "term_years": 31,
            },
        ),
    ],
)
def test_validate_node_rejects_invalid_life_fields(
    field_name: str,
    payload: dict[str, object],
) -> None:
    result = validate_node(_base_state(insurance_type="life", collected_data=payload))

    assert result["quote_step"] == "collect_details"
    assert any(error.startswith(f"{field_name}:") for error in result["validation_errors"])


def test_validate_node_requires_insurance_type() -> None:
    result = validate_node(_base_state(collected_data={"driver_age": 30}))

    assert result["quote_step"] == "collect_details"
    assert result["validation_errors"] == ["insurance_type: insurance type is required"]
