"""Tests for the lightweight demo app fast conversational path."""

import backend.main as main


def test_demo_chat_non_small_talk_question_uses_graph(monkeypatch) -> None:
    monkeypatch.setattr(
        main,
        "compiled_graph",
        type(
            "GraphStub",
            (),
            {
                "invoke": staticmethod(
                    lambda state: {
                        **state,
                        "mode": "conversational",
                        "quote_step": "idle",
                        "messages": [main.AIMessage(content="ShieldBase offers auto insurance, home insurance, and term life insurance.")],
                    }
                )
            },
        )(),
    )
    main._SESSIONS.clear()

    response = main.chat(
        main.ChatRequest(
            session_id="demo-fast",
            message="What types of insurance do you offer?",
        )
    )

    assert response.mode == "conversational"
    assert "auto insurance" in response.reply.lower()
    assert "home insurance" in response.reply.lower()
    assert "term life insurance" in response.reply.lower()


def test_demo_chat_greeting_is_answered_locally_without_rag(monkeypatch) -> None:
    retrieve_calls: list[str] = []

    def _record(message: str) -> list[str]:
        retrieve_calls.append(message)
        return ["KB chunk"]

    monkeypatch.setattr(
        main,
        "compiled_graph",
        type(
            "GraphStub",
            (),
            {"invoke": staticmethod(lambda state: (_ for _ in ()).throw(AssertionError("graph should not run")))},
        )(),
    )
    monkeypatch.setattr(main, "retrieve_lexical", _record)
    main._SESSIONS.clear()

    response = main.chat(
        main.ChatRequest(
            session_id="demo-greeting",
            message="hello",
        )
    )

    assert response.mode == "conversational"
    assert "hello" in response.reply.lower()
    assert retrieve_calls == []


def test_demo_chat_fast_response_preserves_quote_progress_prompt(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    monkeypatch.setattr(
        main,
        "rag_node",
        lambda state: {"retrieved_docs": state["retrieved_docs"], "messages": [main.AIMessage(content="Grounded answer.")]},
    )
    main._SESSIONS.clear()

    first = main.chat(
        main.ChatRequest(
            session_id="demo-quote",
            message="I want an auto quote",
        )
    )
    assert first.mode == "transactional"

    second = main.chat(
        main.ChatRequest(
            session_id="demo-quote",
            message="What does comprehensive auto cover?",
        )
    )

    assert "saved your progress" in second.reply


def test_demo_chat_resume_request_continues_active_quote(monkeypatch) -> None:
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-resume", message="I want an auto quote"))
    response = main.chat(
        main.ChatRequest(
            session_id="demo-resume",
            message="continue my quote",
        )
    )

    assert response.mode == "transactional"
    assert "continue your auto quote" in response.reply.lower()
    assert "vehicle year" in response.reply.lower()
    assert "saved your progress" not in response.reply.lower()


def test_demo_chat_quote_requirements_question_uses_graph(monkeypatch) -> None:
    monkeypatch.setattr(
        main,
        "compiled_graph",
        type(
            "GraphStub",
            (),
            {
                "invoke": staticmethod(
                    lambda state: {
                        **state,
                        "mode": "conversational",
                        "quote_step": "idle",
                        "messages": [
                            main.AIMessage(
                                content="For an auto quote, I need the vehicle year, make, model, driver age, driving history, and coverage level."
                            )
                        ],
                    }
                )
            },
        )(),
    )
    main._SESSIONS.clear()

    response = main.chat(
        main.ChatRequest(
            session_id="demo-help",
            message="What details do you need for an auto quote?",
        )
    )

    assert response.mode == "conversational"
    assert "vehicle year" in response.reply.lower()
    assert "driver" in response.reply.lower()


def test_demo_chat_product_overview_question_uses_graph(monkeypatch) -> None:
    monkeypatch.setattr(
        main,
        "compiled_graph",
        type(
            "GraphStub",
            (),
            {
                "invoke": staticmethod(
                    lambda state: {
                        **state,
                        "mode": "conversational",
                        "quote_step": "idle",
                        "messages": [
                            main.AIMessage(
                                content="ShieldBase offers auto insurance, home insurance, and term life insurance."
                            )
                        ],
                    }
                )
            },
        )(),
    )
    main._SESSIONS.clear()

    response = main.chat(
        main.ChatRequest(
            session_id="demo-overview",
            message="What types of insurance do you offer?",
        )
    )

    assert "auto insurance" in response.reply.lower()
    assert "home insurance" in response.reply.lower()
    assert "term life insurance" in response.reply.lower()


def test_demo_chat_accept_after_detour_resumes_validation_and_generates_quote(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    monkeypatch.setattr(
        main,
        "rag_node",
        lambda state: {"retrieved_docs": state["retrieved_docs"], "messages": [main.AIMessage(content="Grounded coverage answer.")]},
    )
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-accept", message="I want an auto quote"))
    main.chat(main.ChatRequest(session_id="demo-accept", message="2020 toyota corolla"))
    main.chat(main.ChatRequest(session_id="demo-accept", message="driver age 22 clean comprehensive"))
    main.chat(main.ChatRequest(session_id="demo-accept", message="what does comprehensive auto cover?"))
    response = main.chat(main.ChatRequest(session_id="demo-accept", message="accept"))

    assert response.mode == "transactional"
    assert response.quote_step == "idle"
    assert "accepted" in response.reply.lower()


def test_demo_chat_new_quote_after_accept_uses_new_product(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    monkeypatch.setattr(
        main,
        "rag_node",
        lambda state: {"retrieved_docs": state["retrieved_docs"], "messages": [main.AIMessage(content="Grounded answer.")]},
    )
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-reset", message="I want an auto quote"))
    main.chat(main.ChatRequest(session_id="demo-reset", message="2020 toyota corolla"))
    accepted = main.chat(main.ChatRequest(session_id="demo-reset", message="driver age 22 clean comprehensive"))
    follow_up = main.chat(main.ChatRequest(session_id="demo-reset", message="i want a home quote"))

    assert accepted.quote_step == "confirm"
    assert follow_up.insurance_type == "home"
    assert "home insurance" in follow_up.reply.lower()


def test_demo_chat_quote_start_prompts_for_first_required_fields(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    main._SESSIONS.clear()

    response = main.chat(main.ChatRequest(session_id="demo-start", message="i want an auto quote"))

    assert "vehicle year" in response.reply.lower()
    assert "vehicle make" not in response.reply.lower()


def test_demo_chat_restart_during_collection_clears_active_quote(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    monkeypatch.setattr(
        main,
        "rag_node",
        lambda state: {"retrieved_docs": state["retrieved_docs"], "messages": [main.AIMessage(content="Grounded answer.")]},
    )
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-restart", message="I want a home quote"))
    response = main.chat(main.ChatRequest(session_id="demo-restart", message="restart"))

    assert response.quote_step == "idle"
    assert response.insurance_type is None
    assert "cleared the current quote" in response.reply.lower()


def test_demo_chat_mid_quote_details_question_returns_requirements(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    monkeypatch.setattr(
        "backend.graph.nodes.graceful_switch.rag_node",
        lambda state: {
            "retrieved_docs": ["KB chunk"],
            "messages": [
                main.AIMessage(
                    content="For a life quote, I need the applicant's age, health status, coverage amount, and term years."
                )
            ],
        },
    )
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-life-help", message="i want a term life insurance quote"))
    response = main.chat(main.ChatRequest(session_id="demo-life-help", message="what are the details"))

    assert "applicant's age" in response.reply.lower()
    assert "coverage amount" in response.reply.lower()


def test_demo_chat_final_details_auto_generate_quote_without_continue(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-autogen", message="i want a home quote"))
    main.chat(main.ChatRequest(session_id="demo-autogen", message="apartment, new york city, new york"))
    response = main.chat(main.ChatRequest(session_id="demo-autogen", message="100000, comprehensive"))

    assert response.quote_step == "confirm"
    assert "annual premium" in response.reply.lower()


def test_demo_chat_adjusted_coverage_regenerates_quote(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-adjust", message="i want an auto quote"))
    main.chat(main.ChatRequest(session_id="demo-adjust", message="2020 honda fit"))
    response = main.chat(main.ChatRequest(session_id="demo-adjust", message="33 clean standard"))

    assert response.quote_step == "confirm"
    assert "$676.00" in response.reply

    main.chat(main.ChatRequest(session_id="demo-adjust", message="adjust"))
    prompt = main.chat(
        main.ChatRequest(
            session_id="demo-adjust",
            message="coverage level",
        )
    )
    changed = main.chat(
        main.ChatRequest(
            session_id="demo-adjust",
            message="comprehensive",
        )
    )

    assert prompt.quote_step == "collect_details"
    assert "coverage level" in prompt.reply.lower()
    assert changed.quote_step == "confirm"
    assert "$832.00" in changed.reply


def test_demo_chat_adjust_prompt_routes_back_to_transactional_collection(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    monkeypatch.setattr(
        main,
        "rag_node",
        lambda state: {"retrieved_docs": state["retrieved_docs"], "messages": [main.AIMessage(content="Grounded answer.")]},
    )
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-adjust-prompt", message="i want an auto quote"))
    main.chat(main.ChatRequest(session_id="demo-adjust-prompt", message="2020 honda fit"))
    main.chat(main.ChatRequest(session_id="demo-adjust-prompt", message="33 clean standard"))
    main.chat(main.ChatRequest(session_id="demo-adjust-prompt", message="adjust"))
    response = main.chat(
        main.ChatRequest(
            session_id="demo-adjust-prompt",
            message="i want to change the coverage level",
        )
    )

    assert response.mode == "transactional"
    assert response.quote_step == "collect_details"
    assert "coverage level" in response.reply.lower()
    assert "saved your progress" not in response.reply.lower()


def test_demo_chat_field_name_only_after_adjust_stays_transactional(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-adjust-field", message="auto quote"))
    main.chat(main.ChatRequest(session_id="demo-adjust-field", message="2015 honda jazz"))
    main.chat(main.ChatRequest(session_id="demo-adjust-field", message="26 minor basic"))
    main.chat(main.ChatRequest(session_id="demo-adjust-field", message="adjust"))
    response = main.chat(main.ChatRequest(session_id="demo-adjust-field", message="coverage level"))

    assert response.mode == "transactional"
    assert response.quote_step == "collect_details"
    assert "coverage level" in response.reply.lower()
    assert "saved your progress" not in response.reply.lower()


def test_demo_chat_coverage_keyword_after_adjust_stays_transactional(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-adjust-coverage", message="auto quote"))
    main.chat(main.ChatRequest(session_id="demo-adjust-coverage", message="2020 toyota corolla"))
    main.chat(main.ChatRequest(session_id="demo-adjust-coverage", message="23 minor basic"))
    main.chat(main.ChatRequest(session_id="demo-adjust-coverage", message="adjust"))
    response = main.chat(main.ChatRequest(session_id="demo-adjust-coverage", message="coverage"))

    assert response.mode == "transactional"
    assert response.quote_step == "collect_details"
    assert "coverage level" in response.reply.lower()


def test_demo_chat_switch_auto_coverage_updates_quote(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-adjust-switch", message="auto quote"))
    main.chat(main.ChatRequest(session_id="demo-adjust-switch", message="2020 toyota corolla"))
    basic_quote = main.chat(main.ChatRequest(session_id="demo-adjust-switch", message="26 minor basic"))
    main.chat(main.ChatRequest(session_id="demo-adjust-switch", message="adjust"))
    prompt = main.chat(
        main.ChatRequest(
            session_id="demo-adjust-switch",
            message="coverage level",
        )
    )
    updated_quote = main.chat(
        main.ChatRequest(
            session_id="demo-adjust-switch",
            message="standard",
        )
    )

    assert basic_quote.quote_step == "confirm"
    assert "$620.00" in basic_quote.reply
    assert prompt.quote_step == "collect_details"
    assert "coverage level" in prompt.reply.lower()
    assert updated_quote.quote_step == "confirm"
    assert "$806.00" in updated_quote.reply


def test_demo_chat_resume_after_adjust_detour_prompts_for_field_change(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    monkeypatch.setattr(
        "backend.graph.nodes.graceful_switch.rag_node",
        lambda state: {
            "retrieved_docs": ["KB chunk"],
            "messages": [main.AIMessage(content="Grounded answer.")],
        },
    )
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-adjust-resume", message="auto quote"))
    main.chat(main.ChatRequest(session_id="demo-adjust-resume", message="2020 toyota corolla"))
    main.chat(main.ChatRequest(session_id="demo-adjust-resume", message="26 minor basic"))
    main.chat(main.ChatRequest(session_id="demo-adjust-resume", message="adjust"))
    main.chat(main.ChatRequest(session_id="demo-adjust-resume", message="what does standard auto cover?"))
    resumed = main.chat(main.ChatRequest(session_id="demo-adjust-resume", message="continue my quote"))

    assert resumed.mode == "transactional"
    assert "tell me which detail you want to change" in resumed.reply.lower()


def test_demo_chat_to_from_adjustment_uses_target_coverage_level(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-adjust-target", message="auto quote"))
    main.chat(main.ChatRequest(session_id="demo-adjust-target", message="2015 honda jazz"))
    basic_quote = main.chat(main.ChatRequest(session_id="demo-adjust-target", message="26 minor basic"))
    main.chat(main.ChatRequest(session_id="demo-adjust-target", message="adjust"))
    prompt = main.chat(
        main.ChatRequest(
            session_id="demo-adjust-target",
            message="coverage level",
        )
    )
    updated_quote = main.chat(
        main.ChatRequest(
            session_id="demo-adjust-target",
            message="standard",
        )
    )

    assert basic_quote.quote_step == "confirm"
    assert "$645.00" in basic_quote.reply
    assert prompt.quote_step == "collect_details"
    assert "coverage level" in prompt.reply.lower()
    assert updated_quote.quote_step == "confirm"
    assert "$838.50" in updated_quote.reply


def test_demo_chat_adjust_multi_field_auto_details_reasks_and_regenerates(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-adjust-auto-fields", message="auto quote"))
    main.chat(main.ChatRequest(session_id="demo-adjust-auto-fields", message="2022 ford defender"))
    main.chat(main.ChatRequest(session_id="demo-adjust-auto-fields", message="27 major standard"))
    main.chat(main.ChatRequest(session_id="demo-adjust-auto-fields", message="adjust"))

    reprompt = main.chat(
        main.ChatRequest(
            session_id="demo-adjust-auto-fields",
            message="the car year make and model",
        )
    )
    choose_year = main.chat(
        main.ChatRequest(
            session_id="demo-adjust-auto-fields",
            message="vehicle year",
        )
    )
    updated = main.chat(
        main.ChatRequest(
            session_id="demo-adjust-auto-fields",
            message="2015",
        )
    )

    assert reprompt.mode == "transactional"
    assert reprompt.quote_step == "collect_details"
    assert "one" in reprompt.reply.lower()
    assert "vehicle year" in reprompt.reply.lower()
    assert "vehicle make" in reprompt.reply.lower()
    assert choose_year.quote_step == "collect_details"
    assert "vehicle year" in choose_year.reply.lower()
    assert updated.quote_step == "confirm"
    assert "$1,098.50" in updated.reply


def test_demo_chat_adjust_home_quote_enters_edit_mode_instead_of_regenerating(monkeypatch) -> None:
    monkeypatch.setattr(main, "retrieve_lexical", lambda message: ["KB chunk"])
    main._SESSIONS.clear()

    main.chat(main.ChatRequest(session_id="demo-home-adjust", message="home quote"))
    main.chat(main.ChatRequest(session_id="demo-home-adjust", message="apartment Los Angeles, California"))
    quoted = main.chat(main.ChatRequest(session_id="demo-home-adjust", message="$150000 comprehensive"))
    adjusted = main.chat(main.ChatRequest(session_id="demo-home-adjust", message="adjust"))

    assert quoted.quote_step == "confirm"
    assert "$1,125.00" in quoted.reply
    assert adjusted.quote_step == "collect_details"
    assert "tell me which detail you want to change" in adjusted.reply.lower()
