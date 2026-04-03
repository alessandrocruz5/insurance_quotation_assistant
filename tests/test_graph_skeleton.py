"""Defensive tests for the LangGraph state and skeleton workflow."""

from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from backend.graph.edges.conditions import route_after_confirm, route_by_mode, route_quote_step
from backend.graph.graph import build_graph
from backend.graph.nodes.collect_details import collect_details_node
from backend.graph.nodes.confirm_quote import confirm_quote_node
from backend.graph.nodes.generate_quote import generate_quote_node
from backend.graph.nodes.graceful_switch import graceful_switch_node
from backend.graph.nodes.select_product import select_product_node
from backend.graph.nodes.validate import validate_node
from backend.graph.state import create_initial_state


def test_create_initial_state_returns_full_fresh_state() -> None:
    first = create_initial_state(user_input="hello")
    second = create_initial_state()

    assert first["user_input"] == "hello"
    assert first["mode"] == "unknown"
    assert first["quote_step"] == "idle"
    assert first["collected_data"] == {}
    assert first["validation_errors"] == []
    assert first["quote_result"] is None
    assert first["messages"] is not second["messages"]
    assert first["retrieved_docs"] is not second["retrieved_docs"]
    assert first["collected_data"] is not second["collected_data"]


def test_route_by_mode_defaults_invalid_mode_to_conversational() -> None:
    state = create_initial_state()
    state["mode"] = "broken"  # type: ignore[assignment]

    assert route_by_mode(state) == "conversational"


def test_route_quote_step_defaults_invalid_value_to_select_product() -> None:
    state = create_initial_state()
    state["quote_step"] = "broken"  # type: ignore[assignment]

    assert route_quote_step(state) == "select_product"


def test_select_product_node_reprompts_when_product_missing() -> None:
    result = select_product_node(create_initial_state(user_input="help me"))

    assert result["quote_step"] == "select_product"
    assert "auto" in result["messages"][0].content.lower()


def test_collect_details_node_recovers_to_product_selection_when_type_missing() -> None:
    result = collect_details_node(
        create_initial_state(user_input="my driver age is 30", quote_step="collect_details")
    )

    assert result["quote_step"] == "select_product"
    assert "auto, home, or life" in result["messages"][0].content.lower()


def test_validate_node_stub_advances_to_generate() -> None:
    state = create_initial_state()
    state["insurance_type"] = "auto"
    state["collected_data"] = {
        "vehicle_year": 2020,
        "vehicle_make": "Toyota",
        "vehicle_model": "Corolla",
        "driver_age": 30,
        "driving_history": "clean",
        "coverage_level": "basic",
    }

    result = validate_node(state)

    assert result["validation_errors"] == []
    assert result["quote_step"] == "generate"
    assert result["collected_data"]["driver_age"] == 30


def test_generate_quote_node_recovers_when_product_missing() -> None:
    result = generate_quote_node(create_initial_state(quote_step="generate"))

    assert result["quote_step"] == "select_product"
    assert result["quote_result"] is None
    assert "auto, home, or life" in result["messages"][0].content.lower()


def test_generate_quote_node_returns_real_quote_when_product_present() -> None:
    state = create_initial_state()
    state["insurance_type"] = "home"
    state["collected_data"] = {
        "property_type": "house",
        "location": "Austin, TX",
        "estimated_value": 400000,
        "coverage_level": "standard",
    }

    result = generate_quote_node(state)

    assert result["quote_step"] == "confirm"
    assert result["quote_result"]["insurance_type"] == "home"
    assert result["quote_result"]["annual_premium"] == 2500.0


def test_confirm_quote_node_resets_when_quote_missing() -> None:
    result = confirm_quote_node(create_initial_state(user_input="yes", quote_step="confirm"))

    assert result["quote_accepted"] is None
    assert result["quote_step"] == "idle"
    assert result["insurance_type"] is None
    assert result["collected_data"] == {}


def test_graceful_switch_node_preserves_transactional_progress() -> None:
    state = create_initial_state()
    state["mode"] = "transactional"
    state["previous_mode"] = "transactional"
    state["quote_step"] = "collect_details"
    state["insurance_type"] = "auto"
    state["collected_data"] = {"driver_age": 30}
    rag_answer = "Comprehensive auto coverage typically includes collision, theft, and weather damage."

    with patch(
        "backend.graph.nodes.graceful_switch.rag_node",
        return_value={"retrieved_docs": ["KB chunk"], "messages": [AIMessage(content=rag_answer)]},
    ):
        result = graceful_switch_node(state)

    assert result["mode"] == "conversational"
    assert result["messages"][0].content == rag_answer
    assert "saved your progress" in result["messages"][1].content.lower()
    assert "quote_step" not in result
    assert "insurance_type" not in result
    assert "collected_data" not in result


def test_graph_routes_missing_collect_details_context_back_to_select_product() -> None:
    graph = build_graph().compile()
    llm = MagicMock()
    llm.invoke.return_value.content = "transactional"

    with patch("backend.graph.nodes.router.get_llm", return_value=llm):
        result = graph.invoke(
            create_initial_state(
                user_input="my details are ready",
                mode="transactional",
                quote_step="collect_details",
            )
        )

    ai_messages = [message for message in result["messages"] if isinstance(message, AIMessage)]
    assert result["quote_step"] == "select_product"
    assert any("auto, home, or life" in message.content.lower() for message in ai_messages)


def test_graph_preserves_quote_state_during_graceful_switch() -> None:
    graph = build_graph().compile()
    router_llm = MagicMock()
    rag_llm = MagicMock()
    router_llm.invoke.return_value.content = "conversational"
    rag_llm.invoke.return_value.content = "Coverage details."

    with (
        patch("backend.graph.nodes.router.get_llm", return_value=router_llm),
        patch("backend.graph.nodes.graceful_switch.rag_node", return_value={
            "retrieved_docs": ["KB chunk"],
            "messages": [AIMessage(content="Coverage details.")],
        }),
    ):
        result = graph.invoke(
            create_initial_state(
                user_input="what does comprehensive cover?",
                mode="transactional",
                quote_step="collect_details",
                messages=[],
            )
            | {
                "insurance_type": "auto",
                "collected_data": {"driver_age": 30, "vehicle_year": 2020},
            }
        )

    assert result["mode"] == "conversational"
    assert result["quote_step"] == "collect_details"
    assert result["insurance_type"] == "auto"
    assert result["collected_data"] == {"driver_age": 30, "vehicle_year": 2020}
    ai_messages = [message for message in result["messages"] if isinstance(message, AIMessage)]
    assert ai_messages[0].content == "Coverage details."
    assert "continue my quote" in ai_messages[1].content.lower()


def test_route_after_confirm_unknown_input_ends_after_single_reprompt() -> None:
    state = create_initial_state()
    state["quote_step"] = "confirm"
    state["quote_accepted"] = None

    assert route_after_confirm(state) == "end"


def test_confirm_quote_node_starts_new_quote_when_user_requests_different_product() -> None:
    state = create_initial_state(
        user_input="i want a home quote",
        quote_step="confirm",
        insurance_type="auto",
    )
    state["quote_result"] = {
        "insurance_type": "auto",
        "annual_premium": 928.0,
        "monthly_premium": 77.33,
        "currency": "USD",
        "details": {
            "vehicle_year": 2020,
            "vehicle_make": "Toyota",
            "vehicle_model": "Corolla",
            "driver_age": 22,
            "driving_history": "clean",
            "coverage_level": "comprehensive",
        },
    }

    result = confirm_quote_node(state)

    assert result["quote_step"] == "collect_details"
    assert result["insurance_type"] == "home"
    assert result["collected_data"] == {}
    assert result["quote_result"] is None
    assert "home insurance" in result["messages"][0].content.lower()
