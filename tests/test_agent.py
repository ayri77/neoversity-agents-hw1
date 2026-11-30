"""Тести вузлів route і respond на підроблених історіях, без моделі."""

import pytest
from langchain_core.messages import AIMessage

from agent import AgentState, respond, route
from histories import history_no_call, history_no_repeat, history_repeat

# ============================== route ==============================


class TestRoute:
    @pytest.mark.parametrize(
        "stop_reason, messages, expected",
        [
            ("loop", history_repeat, "respond"),
            (None, history_no_repeat, "tools"),
            (None, history_no_call, "respond"),
        ],
    )
    def test_route(self, stop_reason, messages, expected):
        state = AgentState(messages=messages, stop_reason=stop_reason)
        assert route(state) == expected


# ============================== respond ==============================


class TestRespond:
    @pytest.mark.parametrize(
        "stop_reason, messages, expected",
        [
            ("loop", history_no_repeat, "loop"),
            (None, history_no_call, "sample content"),
        ],
    )
    def test_respond(self, stop_reason, messages, expected):
        state = AgentState(messages=messages, stop_reason=stop_reason)
        answer = respond(state)

        assert isinstance(answer["messages"][0], AIMessage)
        assert expected in answer["messages"][0].content
