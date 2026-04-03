"""
Tests for the LangGraph state machine routing.

Unit tests
──────────
  TestRouterNode      : router_node in isolation with mocked LLM (Phase 3)
  TestRouteByMode     : route_by_mode condition function in isolation
  TestRouteQuoteStep  : route_quote_step condition function in isolation
  TestRouteAfterValidate / TestRouteAfterConfirm : edge condition functions

Integration tests
─────────────────
  TestGraphRouting    : compiled_graph.invoke() end-to-end routing assertions
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from backend.graph.edges.conditions import (
    route_after_confirm,
    route_after_validate,
    route_by_mode,
    route_quote_step,
)
from backend.graph.nodes.router import router_node
from backend.graph.state import GraphState


# ── Helpers ───────────────────────────────────────────────────────────────────

def _base_state(**overrides) -> GraphState:
    """Return a minimal valid GraphState with sensible defaults."""
    base: GraphState = {
        "messages": [],
        "user_input": "",
        "mode": "unknown",
        "previous_mode": "",
        "retrieved_docs": [],
        "quote_step": "idle",
        "insurance_type": None,
        "collected_data": {},
        "validation_errors": [],
        "quote_result": None,
        "quote_accepted": None,
    }
    base.update(overrides)  # type: ignore[arg-type]
    return base


# ── router_node unit tests ────────────────────────────────────────────────────

class TestRouterNode:
    """Unit tests for router_node with LLM-based intent classification."""

    @pytest.fixture(autouse=True)
    def _patch_router_llm(self):
        """Patch get_llm at the router module level; never hits real API."""
        self._mock_llm = MagicMock()
        with patch("backend.graph.nodes.router.get_llm", return_value=self._mock_llm):
            yield

    def _classify_as(self, intent: str) -> None:
        self._mock_llm.invoke.return_value.content = intent

    # ── Conversational classifications ────────────────────────────────────────

    def test_greeting_is_conversational(self) -> None:
        self._classify_as("conversational")
        result = router_node(_base_state(user_input="hello"))
        assert result["mode"] == "conversational"

    def test_general_question_is_conversational(self) -> None:
        self._classify_as("conversational")
        result = router_node(_base_state(user_input="what does ShieldBase offer?"))
        assert result["mode"] == "conversational"

    def test_claims_question_is_conversational(self) -> None:
        self._classify_as("conversational")
        result = router_node(_base_state(user_input="how do I file a claim?"))
        assert result["mode"] == "conversational"

    # ── Transactional classifications ─────────────────────────────────────────

    def test_get_a_quote_is_transactional(self) -> None:
        self._classify_as("transactional")
        result = router_node(_base_state(user_input="I want to get a quote"))
        assert result["mode"] == "transactional"

    def test_insurance_keyword_is_transactional(self) -> None:
        self._classify_as("transactional")
        result = router_node(_base_state(user_input="I need insurance"))
        assert result["mode"] == "transactional"

    def test_auto_keyword_is_transactional(self) -> None:
        self._classify_as("transactional")
        result = router_node(_base_state(user_input="auto policy please"))
        assert result["mode"] == "transactional"

    def test_home_keyword_is_transactional(self) -> None:
        self._classify_as("transactional")
        result = router_node(_base_state(user_input="home coverage options"))
        assert result["mode"] == "transactional"

    def test_life_keyword_is_transactional(self) -> None:
        self._classify_as("transactional")
        result = router_node(_base_state(user_input="life policy for my family"))
        assert result["mode"] == "transactional"

    def test_how_much_is_transactional(self) -> None:
        self._classify_as("transactional")
        result = router_node(_base_state(user_input="how much does it cost?"))
        assert result["mode"] == "transactional"

    # ── previous_mode tracking ────────────────────────────────────────────────

    def test_previous_mode_records_prior_mode(self) -> None:
        self._classify_as("conversational")
        result = router_node(_base_state(user_input="hello", mode="transactional"))
        assert result["previous_mode"] == "transactional"

    def test_previous_mode_unknown_on_first_turn(self) -> None:
        self._classify_as("conversational")
        result = router_node(_base_state(user_input="hello", mode="unknown"))
        assert result["previous_mode"] == "unknown"

    # ── LLM response parsing ──────────────────────────────────────────────────

    def test_llm_response_parsed_case_insensitively(self) -> None:
        """'TRANSACTIONAL' from the LLM is normalised to 'transactional'."""
        self._classify_as("TRANSACTIONAL")
        result = router_node(_base_state(user_input="I want a quote"))
        assert result["mode"] == "transactional"

    def test_ambiguous_input_can_be_classified_conversational(self) -> None:
        self._classify_as("conversational")
        result = router_node(_base_state(user_input="can you help me"))
        assert result["mode"] == "conversational"

    def test_mid_flow_conversational_detour_records_transactional_previous_mode(self) -> None:
        self._classify_as("conversational")
        result = router_node(
            _base_state(
                user_input="what does comprehensive auto cover?",
                mode="transactional",
                quote_step="collect_details",
            )
        )
        assert result == {"mode": "conversational", "previous_mode": "transactional"}

    def test_llm_failure_defaults_to_conversational(self) -> None:
        """Any LLM error is caught; router falls back deterministically."""
        self._mock_llm.invoke.side_effect = RuntimeError("API timeout")
        result = router_node(_base_state(user_input="hello"))
        assert result["mode"] == "conversational"

    def test_invalid_llm_label_uses_transactional_keyword_fallback(self) -> None:
        self._classify_as("maybe transactional?")
        result = router_node(_base_state(user_input="I want an auto quote"))
        assert result["mode"] == "transactional"

    def test_non_string_llm_content_uses_conversational_fallback(self) -> None:
        self._mock_llm.invoke.return_value.content = {"intent": "transactional"}
        result = router_node(_base_state(user_input="what is covered by standard home insurance?"))
        assert result["mode"] == "conversational"

    def test_numeric_reply_with_history_falls_back_transactional(self) -> None:
        self._mock_llm.invoke.return_value.content = ""
        prior_messages = [HumanMessage(content="I want an auto insurance quote")]
        result = router_node(_base_state(user_input="2018 Toyota Corolla", messages=prior_messages))
        assert result["mode"] == "transactional"

    def test_invalid_current_mode_is_sanitized_to_unknown(self) -> None:
        self._classify_as("conversational")
        result = router_node(_base_state(user_input="hello", mode="broken"))  # type: ignore[arg-type]
        assert result["previous_mode"] == "unknown"

    # ── LLM is called with conversation history ───────────────────────────────

    def test_llm_receives_conversation_history(self) -> None:
        """Recent messages are forwarded to the LLM for context."""
        self._classify_as("transactional")
        prior_messages = [HumanMessage(content="I was asking about auto insurance")]
        router_node(_base_state(user_input="yes, that one", messages=prior_messages))
        # The LLM should have been called with more than just the system + user messages
        call_args = self._mock_llm.invoke.call_args
        messages_sent = call_args[0][0]
        assert len(messages_sent) > 2  # system + history + user

    def test_llm_receives_only_last_four_valid_messages(self) -> None:
        self._classify_as("conversational")
        prior_messages = [
            HumanMessage(content="first"),
            "not-a-message",
            AIMessage(content="second"),
            HumanMessage(content="third"),
            AIMessage(content="fourth"),
            HumanMessage(content="fifth"),
        ]
        router_node(_base_state(user_input="hello", messages=prior_messages))  # type: ignore[list-item]
        call_args = self._mock_llm.invoke.call_args
        messages_sent = call_args[0][0]
        history_contents = [message.content for message in messages_sent[1:-1]]
        assert history_contents == ["second", "third", "fourth", "fifth"]

    def test_obvious_question_skips_llm_and_uses_heuristic(self) -> None:
        result = router_node(_base_state(user_input="What types of insurance do you offer?"))

        self._mock_llm.invoke.assert_not_called()
        assert result["mode"] == "conversational"


# ── route_by_mode unit tests ──────────────────────────────────────────────────

class TestRouteByMode:
    def test_conversational_routes_to_conversational(self) -> None:
        state = _base_state(mode="conversational", previous_mode="unknown", quote_step="idle")
        assert route_by_mode(state) == "conversational"

    def test_transactional_routes_to_transactional(self) -> None:
        state = _base_state(mode="transactional", previous_mode="unknown", quote_step="idle")
        assert route_by_mode(state) == "transactional"

    def test_mid_flow_switch_routes_to_graceful_switch(self) -> None:
        """User switches from active transactional quote to a conversational query."""
        state = _base_state(
            mode="conversational",
            previous_mode="transactional",
            quote_step="collect_details",
        )
        assert route_by_mode(state) == "graceful_switch"

    def test_no_graceful_switch_when_quote_idle(self) -> None:
        """Switching to conversational when quote is idle is NOT a mid-flow switch."""
        state = _base_state(
            mode="conversational",
            previous_mode="transactional",
            quote_step="idle",
        )
        assert route_by_mode(state) == "conversational"

    def test_no_graceful_switch_when_staying_transactional(self) -> None:
        state = _base_state(
            mode="transactional",
            previous_mode="transactional",
            quote_step="collect_details",
        )
        assert route_by_mode(state) == "transactional"


# ── route_quote_step unit tests ───────────────────────────────────────────────

class TestRouteQuoteStep:
    @pytest.mark.parametrize(
        "quote_step, expected",
        [
            ("idle", "select_product"),
            ("select_product", "select_product"),
            ("collect_details", "collect_details"),
            ("validate", "validate"),
            ("generate", "generate"),
            ("confirm", "confirm"),
        ],
    )
    def test_all_steps_route_correctly(self, quote_step: str, expected: str) -> None:
        state = _base_state(quote_step=quote_step)  # type: ignore[arg-type]
        assert route_quote_step(state) == expected


# ── route_after_validate unit tests ──────────────────────────────────────────

class TestRouteAfterValidate:
    def test_no_errors_routes_to_generate(self) -> None:
        state = _base_state(validation_errors=[])
        assert route_after_validate(state) == "generate"

    def test_errors_routes_to_collect_details(self) -> None:
        state = _base_state(validation_errors=["driver_age is required"])
        assert route_after_validate(state) == "collect_details"


# ── route_after_confirm unit tests ───────────────────────────────────────────

class TestRouteAfterConfirm:
    def test_accepted_routes_to_end(self) -> None:
        state = _base_state(quote_accepted=True)
        assert route_after_confirm(state) == "end"

    def test_rejected_routes_to_end_after_switching_to_edit_mode(self) -> None:
        state = _base_state(quote_accepted=False)
        assert route_after_confirm(state) == "end"

    def test_pending_routes_to_router(self) -> None:
        state = _base_state(quote_accepted=None)
        assert route_after_confirm(state) == "router"


# ── Graph integration tests ───────────────────────────────────────────────────

class TestGraphRouting:
    """End-to-end routing tests using the compiled graph.

    Both the router LLM and the RAG LLM + retriever are patched so no real
    API calls are made. Router defaults to returning 'conversational'; tests
    that exercise transactional paths override it inline.
    """

    @pytest.fixture(autouse=True)
    def _setup(self):
        from backend.graph.graph import compiled_graph
        self.graph = compiled_graph

        self._router_llm = MagicMock()
        self._router_llm.invoke.return_value.content = "conversational"

        self._rag_llm = MagicMock()
        self._rag_llm.invoke.return_value.content = "ShieldBase offers comprehensive coverage."

        with (
            patch("backend.graph.nodes.router.get_llm", return_value=self._router_llm),
            patch("backend.graph.nodes.rag_node.get_rag_llm", return_value=self._rag_llm),
            patch("backend.graph.nodes.rag_node.retrieve", return_value=["KB context chunk"]),
        ):
            yield

    def _invoke(self, user_input: str, **state_overrides) -> GraphState:
        initial = _base_state(user_input=user_input, **state_overrides)
        return self.graph.invoke(initial)

    def _route_transactional(self) -> None:
        self._router_llm.invoke.return_value.content = "transactional"

    # ── Conversational routing ─────────────────────────────────────────────────

    def test_hello_routes_to_conversational(self) -> None:
        result = self._invoke("hello")
        assert result["mode"] == "conversational"

    def test_general_question_routes_to_conversational(self) -> None:
        result = self._invoke("tell me about ShieldBase")
        assert result["mode"] == "conversational"

    def test_conversational_produces_rag_response(self) -> None:
        result = self._invoke("hello")
        contents = [m.content for m in result["messages"] if isinstance(m, AIMessage)]
        # RAG LLM mock returns "ShieldBase offers comprehensive coverage."
        assert any("ShieldBase" in c for c in contents)

    # ── Transactional routing ──────────────────────────────────────────────────

    def test_get_a_quote_routes_to_transactional(self) -> None:
        self._route_transactional()
        result = self._invoke("I want to get a quote")
        assert result["mode"] == "transactional"

    def test_transactional_advances_to_select_product(self) -> None:
        self._route_transactional()
        result = self._invoke("I want to get a quote")
        contents = [m.content for m in result["messages"] if isinstance(m, AIMessage)]
        assert any("auto" in c.lower() or "home" in c.lower() or "life" in c.lower() for c in contents)

    def test_auto_keyword_starts_auto_quote(self) -> None:
        self._route_transactional()
        result = self._invoke("I need auto insurance")
        assert result["mode"] == "transactional"
        assert result["insurance_type"] == "auto"

    def test_home_keyword_starts_home_quote(self) -> None:
        self._route_transactional()
        result = self._invoke("home coverage please")
        assert result["insurance_type"] == "home"

    def test_life_keyword_starts_life_quote(self) -> None:
        self._route_transactional()
        result = self._invoke("I want a life policy")
        assert result["insurance_type"] == "life"

    # ── Mid-flow graceful switch ───────────────────────────────────────────────

    def test_graceful_switch_mid_flow(self) -> None:
        """Conversational question while in active quote → graceful_switch_node.

        Router LLM defaults to 'conversational'; the active quote state triggers
        the graceful-switch path in route_by_mode.
        """
        with patch(
            "backend.graph.nodes.graceful_switch.rag_node",
            return_value={
                "retrieved_docs": ["KB context chunk"],
                "messages": [AIMessage(content="ShieldBase support is available during normal business hours.")],
            },
        ):
            result = self._invoke(
                "what are your office hours?",
                mode="transactional",
                previous_mode="transactional",
                quote_step="collect_details",
            )
        assert result["mode"] == "conversational"
        contents = [m.content for m in result["messages"] if isinstance(m, AIMessage)]
        assert any("business hours" in c.lower() for c in contents)
        assert any("continue my quote" in c.lower() or "saved your progress" in c.lower() for c in contents)

    # ── Transactional graph flow ──────────────────────────────────────────────

    def test_validate_step_triggers_generate_in_same_run(self) -> None:
        """Starting at validate step: valid details trigger quote generation."""
        self._route_transactional()
        result = self._invoke(
            "here are my details",
            mode="transactional",
            previous_mode="transactional",
            quote_step="validate",
            insurance_type="auto",
            collected_data={
                "vehicle_year": 2020,
                "vehicle_make": "Toyota",
                "vehicle_model": "Corolla",
                "driver_age": 30,
                "driving_history": "clean",
                "coverage_level": "basic",
            },
        )
        assert result["quote_result"] is not None
        assert result["quote_result"]["insurance_type"] == "auto"
        assert result["quote_step"] == "confirm"

    def test_confirm_step_accepts_quote(self) -> None:
        """At confirm step, accepted quotes transition to terminal idle state."""
        self._route_transactional()
        result = self._invoke(
            "yes, looks good",
            mode="transactional",
            previous_mode="transactional",
            quote_step="confirm",
            insurance_type="auto",
            quote_result={"insurance_type": "auto", "annual_premium": 999.00, "currency": "USD"},
        )
        assert result["quote_accepted"] is True
        assert result["quote_step"] == "idle"
