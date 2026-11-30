"""Тести вузлів agent, route і respond без моделі: підроблені історії та відповідь моделі."""

import pytest
from langchain_core.messages import AIMessage, SystemMessage

import config
from agent import AgentState, PromptsError, agent, prepare_agent, respond, route
from histories import history_no_call, history_no_repeat, history_repeat
from prompts import SYSTEM_PROMPTS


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


# ============================== agent ==============================


class FakeModel:
    """Підроблена модель: запам'ятовує запит і повертає готову відповідь."""

    def __init__(self, reply: AIMessage) -> None:
        self.reply = reply
        self.request = None

    def invoke(self, request: list) -> AIMessage:
        self.request = request
        return self.reply


def test_agent_ok(monkeypatch):
    monkeypatch.setitem(SYSTEM_PROMPTS, "test", "test prompt. current time: {current_date}")
    monkeypatch.setattr(config, "PROMPT_VERSION", "test")

    fake_answer = AIMessage("ok")

    llm = FakeModel(fake_answer)
    state = AgentState(messages=history_no_call, steps=3)
    out = agent(state, llm)

    assert isinstance(llm.request[0], SystemMessage)
    system_prompt = llm.request[0].content
    assert system_prompt == f"test prompt. current time: {config.now().strftime("%Y-%m-%d %H:%M")}"
    assert llm.request[1:] == history_no_call
    assert out["messages"] == [fake_answer]
    assert out["steps"] == 4


def test_agent_error(monkeypatch):
    monkeypatch.setattr(config, "PROMPT_VERSION", "fake")
    monkeypatch.setattr(config, "LLM_PROVIDER", "fake")

    with pytest.raises(PromptsError):
        prepare_agent()
