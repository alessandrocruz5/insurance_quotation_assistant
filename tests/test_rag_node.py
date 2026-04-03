"""Defensive tests for the conversational RAG node."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from backend.graph.nodes.rag_node import rag_node
from backend.graph.state import GraphState


def _base_state(**overrides) -> GraphState:
    base: GraphState = {
        "messages": [],
        "user_input": "",
        "mode": "conversational",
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


@pytest.fixture
def mock_retrieve():
    with patch("backend.graph.nodes.rag_node.retrieve") as m:
        m.return_value = ["Default KB context chunk."]
        yield m


@pytest.fixture(autouse=True)
def mock_lexical_retrieve():
    with patch("backend.graph.nodes.rag_node.retrieve_lexical", return_value=[]):
        yield


@pytest.fixture
def mock_rag_llm():
    llm = MagicMock()
    llm.invoke.return_value.content = "Default test answer."
    with patch("backend.graph.nodes.rag_node.get_rag_llm", return_value=llm):
        yield llm


class TestRagNodeGrounding:
    @pytest.mark.parametrize(
        "question, llm_answer",
        [
            (
                "What insurance products does ShieldBase offer?",
                "ShieldBase offers auto, home, and life insurance products.",
            ),
            (
                "How does auto insurance work at ShieldBase?",
                "Auto insurance at ShieldBase covers liability and collision damage.",
            ),
            (
                "What does ShieldBase home insurance cover?",
                "Home insurance covers your dwelling, personal property, and liability.",
            ),
            (
                "How do I file a claim at ShieldBase?",
                "Contact ShieldBase claims support within 30 days of the incident.",
            ),
            (
                "What are the life insurance coverage tiers?",
                "ShieldBase life insurance has basic, standard, and comprehensive tiers.",
            ),
        ],
    )
    def test_kb_question_returns_llm_answer(
        self,
        question: str,
        llm_answer: str,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        kb_docs = [f"Relevant KB content for: {question[:30]}"]
        mock_retrieve.return_value = kb_docs
        mock_rag_llm.invoke.return_value.content = llm_answer

        result = rag_node(_base_state(user_input=question))

        mock_retrieve.assert_called_once_with(question)
        assert result["retrieved_docs"] == kb_docs
        ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
        assert len(ai_messages) == 1
        assert ai_messages[0].content == llm_answer

    def test_retrieved_docs_included_in_system_prompt(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        docs = ["Chunk A: deductible details.", "Chunk B: premium calculation."]
        mock_retrieve.return_value = docs
        mock_rag_llm.invoke.return_value.content = "Here is your answer."

        rag_node(_base_state(user_input="tell me about deductibles"))

        call_args = mock_rag_llm.invoke.call_args
        system_content = call_args[0][0][0].content
        assert "Chunk A: deductible details." in system_content
        assert "Chunk B: premium calculation." in system_content

    def test_no_context_placeholder_when_retrieve_returns_empty(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        mock_retrieve.return_value = []
        mock_rag_llm.invoke.return_value.content = "I could not find relevant info."

        rag_node(_base_state(user_input="very obscure question"))

        call_args = mock_rag_llm.invoke.call_args
        system_content = call_args[0][0][0].content
        assert "No relevant information" in system_content

    def test_out_of_scope_response_is_returned_as_is(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        mock_retrieve.return_value = []
        decline = (
            "I'm sorry, I can only help with ShieldBase insurance questions. "
            "Would you like to know about our auto, home, or life coverage?"
        )
        mock_rag_llm.invoke.return_value.content = decline

        result = rag_node(_base_state(user_input="What is the weather like today?"))

        ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
        assert ai_messages[0].content == decline

    def test_system_prompt_instructs_llm_to_decline_out_of_scope(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        """The system prompt must contain explicit guidance to decline off-topic queries."""
        mock_retrieve.return_value = []
        mock_rag_llm.invoke.return_value.content = "Decline."

        rag_node(_base_state(user_input="Tell me a joke."))

        call_args = mock_rag_llm.invoke.call_args
        system_content = call_args[0][0][0].content
        assert "not about ShieldBase" in system_content or "politely decline" in system_content

    def test_llm_failure_returns_user_friendly_message(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        mock_retrieve.return_value = ["Some context"]
        mock_rag_llm.invoke.side_effect = RuntimeError("API timeout")

        result = rag_node(_base_state(user_input="what is auto insurance?"))

        ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
        assert len(ai_messages) == 1
        content = ai_messages[0].content.lower()
        assert "shieldbase knowledge base" in content or "try again" in content

    def test_llm_failure_still_populates_retrieved_docs(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        docs = ["Context chunk 1", "Context chunk 2"]
        mock_retrieve.return_value = docs
        mock_rag_llm.invoke.side_effect = RuntimeError("Rate limit")

        result = rag_node(_base_state(user_input="some question"))

        assert result["retrieved_docs"] == docs


class TestRagNodeDefensiveBoundaries:
    def test_product_overview_question_returns_all_three_product_lines(self) -> None:
        result = rag_node(_base_state(user_input="what are your insurance types"))

        content = result["messages"][0].content.lower()
        assert "auto insurance" in content
        assert "home insurance" in content
        assert "life insurance" in content
        assert result["retrieved_docs"] == []

    def test_product_availability_question_returns_deterministic_home_answer(self) -> None:
        result = rag_node(_base_state(user_input="do you have home insurance?"))

        content = result["messages"][0].content.lower()
        assert "yes" in content
        assert "home insurance" in content
        assert "homeowners" in content
        assert result["retrieved_docs"] == []

    def test_follow_up_tiers_question_uses_recent_home_context_for_retrieval(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        mock_rag_llm.invoke.return_value.content = "Home tiers are Basic, Standard, and Comprehensive."

        state = _base_state(
            user_input="give me more details about the tiers",
            messages=[
                HumanMessage(content="give me more details about home insurance"),
                AIMessage(content="Home insurance overview."),
            ],
        )

        rag_node(state)

        retrieval_query = mock_retrieve.call_args[0][0]
        system_content = mock_rag_llm.invoke.call_args[0][0][0].content
        assert "home insurance" in retrieval_query.lower()
        assert "recent conversation" in system_content.lower()
        assert "give me more details about home insurance" in system_content.lower()

    def test_small_talk_skips_retrieval_and_llm(self) -> None:
        with (
            patch("backend.graph.nodes.rag_node.retrieve") as mock_retrieve,
            patch("backend.graph.nodes.rag_node.retrieve_lexical") as mock_lexical,
            patch("backend.graph.nodes.rag_node.get_rag_llm") as mock_llm,
        ):
            result = rag_node(_base_state(user_input="hello"))

        mock_retrieve.assert_not_called()
        mock_lexical.assert_not_called()
        mock_llm.assert_not_called()
        ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
        assert "hello" in ai_messages[0].content.lower()

    def test_lexical_retrieval_is_preferred_before_vector_retrieval(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        with patch("backend.graph.nodes.rag_node.retrieve_lexical", return_value=["Lexical chunk"]):
            result = rag_node(_base_state(user_input="What coverage do you offer?"))

        mock_retrieve.assert_not_called()
        assert result["retrieved_docs"] == ["Lexical chunk"]

    def test_existing_retrieved_docs_are_reused_without_calling_retrieve(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        docs = ["Existing chunk from prior retrieval step."]
        mock_rag_llm.invoke.return_value.content = "Grounded answer."

        result = rag_node(_base_state(user_input="What does home insurance cover?", retrieved_docs=docs))

        mock_retrieve.assert_not_called()
        assert result["retrieved_docs"] == docs

    def test_retrieval_failure_falls_back_to_empty_context_and_still_answers(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        mock_retrieve.side_effect = RuntimeError("vector store unavailable")
        mock_rag_llm.invoke.return_value.content = "I do not have enough information to answer that fully."

        result = rag_node(_base_state(user_input="What are ShieldBase deductibles?"))

        assert result["retrieved_docs"] == []
        system_content = mock_rag_llm.invoke.call_args[0][0][0].content
        assert "No relevant information found in the knowledge base." in system_content
        assert result["messages"][0].content == "I do not have enough information to answer that fully."

    def test_llm_failure_uses_deterministic_summary_when_docs_exist(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        mock_retrieve.return_value = ["ShieldBase offers auto, home, and life insurance coverage."]
        mock_rag_llm.invoke.side_effect = RuntimeError("timeout")

        with patch("backend.graph.nodes.rag_node.retrieve_lexical", return_value=[]):
            result = rag_node(_base_state(user_input="What types of insurance do you offer?"))

        content = result["messages"][0].content
        assert "ShieldBase knowledge base" in content
        assert "auto, home, and life insurance" in content

    def test_blank_user_input_skips_retrieval_and_llm(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        result = rag_node(_base_state(user_input="   "))

        mock_retrieve.assert_not_called()
        mock_rag_llm.invoke.assert_not_called()
        assert "Please ask a question" in result["messages"][0].content
        assert result["retrieved_docs"] == []

    def test_non_string_user_input_is_treated_as_blank(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        result = rag_node(_base_state(user_input=123))  # type: ignore[arg-type]

        mock_retrieve.assert_not_called()
        mock_rag_llm.invoke.assert_not_called()
        assert "ShieldBase insurance products" in result["messages"][0].content

    def test_non_string_docs_in_state_are_filtered_before_prompting(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        mock_rag_llm.invoke.return_value.content = "Filtered docs answer."

        result = rag_node(
            _base_state(
                user_input="Tell me about pricing tiers.",
                retrieved_docs=["Valid chunk", "", None, 42, "  Another chunk  "],  # type: ignore[list-item]
            )
        )

        mock_retrieve.assert_not_called()
        assert result["retrieved_docs"] == ["Valid chunk", "Another chunk"]
        system_content = mock_rag_llm.invoke.call_args[0][0][0].content
        assert "Valid chunk" in system_content
        assert "Another chunk" in system_content

    def test_empty_llm_string_uses_safe_fallback_message(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        mock_retrieve.return_value = ["Coverage chunk"]
        mock_rag_llm.invoke.return_value.content = "   "

        result = rag_node(_base_state(user_input="What does standard auto cover?"))

        assert "couldn't generate a reliable answer" in result["messages"][0].content

    def test_structured_llm_content_is_joined_when_possible(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        mock_retrieve.return_value = ["Claims chunk"]
        mock_rag_llm.invoke.return_value.content = [
            {"text": "Claims usually require"},
            {"text": "supporting documentation."},
        ]

        result = rag_node(_base_state(user_input="How do claims work?"))

        assert result["messages"][0].content == "Claims usually require supporting documentation."

    def test_unusable_llm_content_uses_safe_fallback_message(
        self,
        mock_retrieve: MagicMock,
        mock_rag_llm: MagicMock,
    ) -> None:
        mock_retrieve.return_value = ["Coverage chunk"]
        mock_rag_llm.invoke.return_value.content = {"text": "wrong shape"}

        result = rag_node(_base_state(user_input="What is covered?"))

        assert "couldn't generate a reliable answer" in result["messages"][0].content
