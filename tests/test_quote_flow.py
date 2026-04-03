"""Transactional flow tests for quote collection, pricing, and confirmation."""

from langchain_core.messages import AIMessage

from backend.graph.nodes.collect_details import collect_details_node
from backend.graph.nodes.confirm_quote import confirm_quote_node
from backend.graph.nodes.generate_quote import generate_quote_node
from backend.graph.nodes.select_product import select_product_node
from backend.graph.nodes.validate import validate_node
from backend.graph.state import GraphState


def _base_state(**overrides: object) -> GraphState:
    state: GraphState = {
        "messages": [],
        "user_input": "",
        "mode": "transactional",
        "previous_mode": "",
        "retrieved_docs": [],
        "quote_step": "select_product",
        "insurance_type": None,
        "collected_data": {},
        "edit_target": None,
        "validation_errors": [],
        "quote_result": None,
        "quote_accepted": None,
    }
    state.update(overrides)
    return state


def test_full_auto_quote_flow() -> None:
    selected = select_product_node(_base_state(user_input="I need auto insurance"))
    assert selected["insurance_type"] == "auto"
    assert selected["quote_step"] == "collect_details"

    partial = collect_details_node(
        _base_state(
            user_input="2020 Toyota Corolla",
            quote_step="collect_details",
            insurance_type="auto",
            collected_data={},
        )
    )
    assert partial["quote_step"] == "collect_details"
    assert partial["collected_data"]["vehicle_make"] == "Toyota"
    assert "driver" in partial["messages"][0].content.lower()

    completed = collect_details_node(
        _base_state(
            user_input="driver age 22 clean comprehensive",
            quote_step="collect_details",
            insurance_type="auto",
            collected_data=partial["collected_data"],
        )
    )
    assert completed["quote_step"] == "validate"

    validated = validate_node(_base_state(insurance_type="auto", collected_data=completed["collected_data"]))
    generated = generate_quote_node(
        _base_state(
            insurance_type="auto",
            quote_step="generate",
            collected_data=validated["collected_data"],
        )
    )
    assert generated["quote_result"]["annual_premium"] == 928.0
    assert generated["quote_step"] == "confirm"

    confirmed = confirm_quote_node(
        _base_state(
            user_input="accept",
            quote_step="confirm",
            quote_result=generated["quote_result"],
        )
    )
    assert confirmed["quote_accepted"] is True
    assert "accepted" in confirmed["messages"][0].content.lower()


def test_full_home_quote_flow() -> None:
    selected = select_product_node(_base_state(user_input="quote my home policy"))
    collected = collect_details_node(
        _base_state(
            user_input="house location is Austin, TX value 400000 standard",
            quote_step="collect_details",
            insurance_type=selected["insurance_type"],
        )
    )
    assert collected["quote_step"] == "validate"

    validated = validate_node(_base_state(insurance_type="home", collected_data=collected["collected_data"]))
    generated = generate_quote_node(
        _base_state(
            insurance_type="home",
            quote_step="generate",
            collected_data=validated["collected_data"],
        )
    )

    assert generated["quote_result"]["annual_premium"] == 2500.0
    assert "monthly premium" in generated["messages"][0].content.lower()


def test_full_life_quote_flow() -> None:
    selected = select_product_node(_base_state(user_input="life quote please"))
    collected = collect_details_node(
        _base_state(
            user_input="age 45 good coverage amount 500000 term 20",
            quote_step="collect_details",
            insurance_type=selected["insurance_type"],
        )
    )
    assert collected["quote_step"] == "validate"

    validated = validate_node(_base_state(insurance_type="life", collected_data=collected["collected_data"]))
    generated = generate_quote_node(
        _base_state(
            insurance_type="life",
            quote_step="generate",
            collected_data=validated["collected_data"],
        )
    )

    assert generated["quote_result"]["annual_premium"] == 3500.0
    assert generated["quote_result"]["details"]["term_years"] == 20


def test_collect_details_reasks_only_failed_field_after_validation_error() -> None:
    result = collect_details_node(
        _base_state(
            user_input="",
            quote_step="collect_details",
            insurance_type="auto",
            collected_data={
                "vehicle_year": 2020,
                "vehicle_make": "Toyota",
                "vehicle_model": "Corolla",
                "driver_age": 12,
                "driving_history": "clean",
                "coverage_level": "basic",
            },
            validation_errors=["driver_age: driver_age must be between 16 and 100"],
        )
    )

    assert result["quote_step"] == "collect_details"
    assert "primary driver" in result["messages"][0].content.lower()
    assert "vehicle year" not in result["messages"][0].content.lower()


def test_collect_details_extracts_bare_make_and_model_during_active_auto_quote() -> None:
    result = collect_details_node(
        _base_state(
            user_input="honda fit",
            quote_step="collect_details",
            insurance_type="auto",
            collected_data={"vehicle_year": 2015},
        )
    )

    assert result["collected_data"]["vehicle_make"] == "honda"
    assert result["collected_data"]["vehicle_model"] == "fit"
    assert "primary driver" in result["messages"][0].content.lower()


def test_collect_details_extracts_compact_auto_driver_inputs() -> None:
    result = collect_details_node(
        _base_state(
            user_input="22 clean comprehensive",
            quote_step="collect_details",
            insurance_type="auto",
            collected_data={"vehicle_year": 2020, "vehicle_make": "Toyota", "vehicle_model": "Corolla"},
        )
    )

    assert result["collected_data"]["driver_age"] == 22
    assert result["collected_data"]["driving_history"] == "clean"
    assert result["collected_data"]["coverage_level"] == "comprehensive"
    assert result["quote_step"] == "validate"


def test_collect_details_prompts_for_specific_field_when_edit_requested() -> None:
    result = collect_details_node(
        _base_state(
            user_input="coverage level",
            quote_step="collect_details",
            insurance_type="auto",
            quote_accepted=False,
            collected_data={
                "vehicle_year": 2020,
                "vehicle_make": "Honda",
                "vehicle_model": "Fit",
                "driver_age": 33,
                "driving_history": "clean",
                "coverage_level": "standard",
            },
        )
    )

    assert result["quote_step"] == "collect_details"
    assert result["edit_target"] == "coverage_level"
    assert "coverage level" in result["messages"][0].content.lower()


def test_collect_details_reprompts_when_multiple_edit_fields_are_requested() -> None:
    result = collect_details_node(
        _base_state(
            user_input="the car year make and model",
            quote_step="collect_details",
            insurance_type="auto",
            quote_accepted=False,
            collected_data={
                "vehicle_year": 2022,
                "vehicle_make": "Ford",
                "vehicle_model": "Defender",
                "driver_age": 27,
                "driving_history": "major",
                "coverage_level": "standard",
            },
        )
    )

    assert result["collected_data"]["vehicle_year"] == 2022
    assert result["collected_data"]["vehicle_make"] == "Ford"
    assert result["collected_data"]["vehicle_model"] == "Defender"
    assert result["edit_target"] is None
    assert result["collected_data"]["driver_age"] == 27
    assert result["quote_step"] == "collect_details"
    assert "one" in result["messages"][0].content.lower()
    assert "vehicle year" in result["messages"][0].content.lower()
    assert "vehicle make" in result["messages"][0].content.lower()


def test_collect_details_prompts_for_new_value_when_editing_coverage_level() -> None:
    result = collect_details_node(
        _base_state(
            user_input="i want to change from standard to comprehensive",
            quote_step="collect_details",
            insurance_type="auto",
            quote_accepted=False,
            collected_data={
                "vehicle_year": 2020,
                "vehicle_make": "Honda",
                "vehicle_model": "Fit",
                "driver_age": 33,
                "driving_history": "clean",
                "coverage_level": "standard",
            },
        )
    )

    assert result["collected_data"]["coverage_level"] == "standard"
    assert result["edit_target"] == "coverage_level"
    assert result["quote_step"] == "collect_details"
    assert "coverage level" in result["messages"][0].content.lower()


def test_collect_details_applies_new_value_for_selected_edit_target() -> None:
    result = collect_details_node(
        _base_state(
            user_input="standard",
            quote_step="collect_details",
            insurance_type="auto",
            quote_accepted=False,
            edit_target="coverage_level",
            collected_data={
                "vehicle_year": 2015,
                "vehicle_make": "Honda",
                "vehicle_model": "Jazz",
                "driver_age": 26,
                "driving_history": "minor",
                "coverage_level": "basic",
            },
        )
    )

    assert result["collected_data"]["coverage_level"] == "standard"
    assert result["edit_target"] is None
    assert result["quote_step"] == "validate"


def test_collect_details_extracts_bare_location_for_home_quote() -> None:
    result = collect_details_node(
        _base_state(
            user_input="Los Angeles, California",
            quote_step="collect_details",
            insurance_type="home",
            collected_data={"property_type": "house", "estimated_value": 600000, "coverage_level": "standard"},
        )
    )

    assert result["collected_data"]["location"] == "Los Angeles California"
    assert result["quote_step"] == "validate"


def test_collect_details_does_not_treat_adjust_as_home_location() -> None:
    result = collect_details_node(
        _base_state(
            user_input="adjust",
            quote_step="collect_details",
            insurance_type="home",
            quote_accepted=False,
            edit_target=None,
            collected_data={
                "property_type": "apartment",
                "location": "Los Angeles California",
                "estimated_value": 150000,
                "coverage_level": "comprehensive",
            },
        )
    )

    assert result["quote_step"] == "collect_details"
    assert result["collected_data"]["location"] == "Los Angeles California"
    assert "tell me which detail you want to change" in result["messages"][0].content.lower()


def test_collect_details_extracts_compact_home_inputs() -> None:
    result = collect_details_node(
        _base_state(
            user_input="Los Angeles, California 600000 standard",
            quote_step="collect_details",
            insurance_type="home",
            collected_data={"property_type": "house"},
        )
    )

    assert result["collected_data"]["location"] == "Los Angeles California"
    assert result["collected_data"]["estimated_value"] == 600000
    assert result["collected_data"]["coverage_level"] == "standard"
    assert result["quote_step"] == "validate"


def test_collect_details_extracts_compact_life_age_and_health() -> None:
    result = collect_details_node(
        _base_state(
            user_input="80 fair",
            quote_step="collect_details",
            insurance_type="life",
            collected_data={},
        )
    )

    assert result["collected_data"]["age"] == 80
    assert result["collected_data"]["health_status"] == "fair"
    assert "coverage amount" in result["messages"][0].content.lower()


def test_collect_details_extracts_bare_life_term_years() -> None:
    result = collect_details_node(
        _base_state(
            user_input="10 years",
            quote_step="collect_details",
            insurance_type="life",
            collected_data={"age": 55, "health_status": "fair", "coverage_amount": 100000},
        )
    )

    assert result["collected_data"]["term_years"] == 10
    assert result["quote_step"] == "validate"


def test_generate_quote_refuses_invalid_data_and_returns_to_collection() -> None:
    result = generate_quote_node(
        _base_state(
            insurance_type="life",
            quote_step="generate",
            collected_data={
                "age": 42,
                "health_status": "good",
                "coverage_amount": -1,
                "term_years": 20,
            },
        )
    )

    assert result["quote_step"] == "collect_details"
    assert result["quote_result"] is None
    assert any(error.startswith("coverage_amount:") for error in result["validation_errors"])


def test_confirm_quote_adjust_clears_stale_quote_for_edits() -> None:
    quote_result = {"insurance_type": "home", "annual_premium": 2500.0, "currency": "USD"}

    result = confirm_quote_node(
        _base_state(user_input="adjust the value", quote_step="confirm", quote_result=quote_result)
    )

    assert result["quote_accepted"] is False
    assert result["quote_step"] == "collect_details"
    assert result["quote_result"] is None
    assert "kept your previous answers" in result["messages"][0].content.lower()


def test_collect_details_reprompts_for_edit_target_when_adjusting_without_missing_fields() -> None:
    result = collect_details_node(
        _base_state(
            user_input="continue my quote",
            quote_step="collect_details",
            insurance_type="auto",
            quote_accepted=False,
            edit_target=None,
            collected_data={
                "vehicle_year": 2020,
                "vehicle_make": "Toyota",
                "vehicle_model": "Corolla",
                "driver_age": 26,
                "driving_history": "minor",
                "coverage_level": "basic",
            },
        )
    )

    assert result["quote_step"] == "collect_details"
    assert "tell me which detail you want to change" in result["messages"][0].content.lower()


def test_collect_details_reprompts_for_edit_target_when_adjusting_home_without_missing_fields() -> None:
    result = collect_details_node(
        _base_state(
            user_input="continue my quote",
            quote_step="collect_details",
            insurance_type="home",
            quote_accepted=False,
            edit_target=None,
            collected_data={
                "property_type": "apartment",
                "location": "Los Angeles California",
                "estimated_value": 150000,
                "coverage_level": "comprehensive",
            },
        )
    )

    assert result["quote_step"] == "collect_details"
    assert "tell me which detail you want to change" in result["messages"][0].content.lower()


def test_collect_details_reprompts_for_edit_target_when_adjusting_life_without_missing_fields() -> None:
    result = collect_details_node(
        _base_state(
            user_input="adjust",
            quote_step="collect_details",
            insurance_type="life",
            quote_accepted=False,
            edit_target=None,
            collected_data={
                "age": 42,
                "health_status": "good",
                "coverage_amount": 250000,
                "term_years": 20,
            },
        )
    )

    assert result["quote_step"] == "collect_details"
    assert result["collected_data"]["coverage_amount"] == 250000
    assert "tell me which detail you want to change" in result["messages"][0].content.lower()


def test_confirm_quote_restart_clears_transaction_state() -> None:
    quote_result = {"insurance_type": "auto", "annual_premium": 928.0, "currency": "USD"}

    result = confirm_quote_node(
        _base_state(
            user_input="restart",
            quote_step="confirm",
            insurance_type="auto",
            collected_data={"driver_age": 22},
            quote_result=quote_result,
        )
    )

    assert result["quote_step"] == "idle"
    assert result["insurance_type"] is None
    assert result["collected_data"] == {}
    assert result["quote_result"] is None


def test_confirm_quote_unknown_input_reprompts_without_losing_state() -> None:
    quote_result = {"insurance_type": "auto", "annual_premium": 1040.0, "currency": "USD"}

    result = confirm_quote_node(
        _base_state(user_input="maybe later", quote_step="confirm", quote_result=quote_result)
    )

    assert result["quote_step"] == "confirm"
    assert result["quote_accepted"] is None
    assert isinstance(result["messages"][0], AIMessage)
    assert "accept, adjust, or restart" in result["messages"][0].content.lower()
