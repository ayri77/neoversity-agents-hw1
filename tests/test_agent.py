from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest
import time
import config

from agent import AgentState, _find_repeat, _timed_out, _steps_exceeded, guard, route, respond

@pytest.mark.parametrize(
    "steps, expected",
    [(10, True), (9, False)]
)
def test_steps_exceeded(monkeypatch, steps, expected):
    monkeypatch.setattr(config, "MAX_STEPS", 10)
    assert _steps_exceeded(steps) == expected


def _ai_call(name: str, args: dict, call_id: str) -> AIMessage:
    """Відповідь моделі з одним викликом інструмента."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])
history_repeat = [
    HumanMessage("що в автозапуску?"),
    _ai_call("get_inventory", {"sections": ["startup"]}, "call_1"),
    ToolMessage("{}", tool_call_id="call_1"),
    _ai_call("get_inventory", {"sections": ["startup"]}, "call_2"),
]
history_no_repeat = [
    HumanMessage("що в автозапуску?"),
    _ai_call("get_inventory", {"sections": ["startup"]}, "call_1"),
    ToolMessage("{}", tool_call_id="call_1"),
    _ai_call("get_inventory", {"sections": ["startup, os"]}, "call_2"),
]
history_ABA = [
    HumanMessage("що в автозапуску?"),
    _ai_call("get_inventory", {"sections": ["startup"]}, "call_1"),
    ToolMessage("{}", tool_call_id="call_1"),
    _ai_call("get_inventory", {"sections": ["os"]}, "call_2"),
    ToolMessage("{}", tool_call_id="call_1"),
    _ai_call("get_inventory", {"sections": ["startup"]}, "call_2"),
]
history_ABA_keys = [
    HumanMessage("що в автозапуску?"),
    _ai_call("get_inventory", {"sections": ["startup"], "at": "2026-11-21 14:00:00+01:00"}, "call_1"),
    ToolMessage("{}", tool_call_id="call_1"),
    _ai_call("get_inventory", {"sections": ["os"]}, "call_2"),
    ToolMessage("{}", tool_call_id="call_1"),
    _ai_call("get_inventory", {"sections": ["startup"]}, "call_2"),
]
history_repeat_keys_order = [
    HumanMessage("що в автозапуску?"),
    _ai_call("get_inventory", {"sections": ["startup"], "at": "2026-11-21 14:00:00+01:00"}, "call_1"),
    ToolMessage("{}", tool_call_id="call_1"),
    _ai_call("get_inventory", {"at": "2026-11-21 14:00:00+01:00", "sections": ["startup"]}, "call_2"),
]
history_repeat_diff_name = [
    HumanMessage("що в автозапуску?"),
    _ai_call("get_inventory", {"sections": ["startup"]}, "call_1"),
    ToolMessage("{}", tool_call_id="call_1"),
    _ai_call("get_resource_metrics", {"sections": ["startup"]}, "call_2"),
]


@pytest.mark.parametrize(
    "messages, expected",
    [
        pytest.param(history_repeat, True, id="repeat"),
        pytest.param(history_no_repeat, False, id="no-repeat"),
        pytest.param(history_ABA, True, id="ABA"),
        pytest.param(history_ABA_keys, False, id="ABA-diff-keys"),
        pytest.param(history_repeat_keys_order, True, id="repeat-keys-order"),
        pytest.param(history_repeat_diff_name, False, id="diff-name"),
    ]
)
def test_find_repeat(messages, expected):
    assert _find_repeat(messages) == expected

@pytest.mark.parametrize(
    "elapsed, expected",
    [
        (1000, True),
        (50, False),
    ]
)
def test_timed_out(monkeypatch, elapsed, expected):
    monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)
    assert _timed_out(time.monotonic() - elapsed) == expected

history_no_call = [
    HumanMessage("що в автозапуску?"),
    _ai_call("get_inventory", {"sections": ["startup"]}, "call_1"),
    ToolMessage("{}", tool_call_id="call_1"),
    AIMessage(content="sample content"),
]

def test_guard_no_guard(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 10)
    monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)
    
    started_at = time.monotonic() - 200
    steps = 11
    
    state = AgentState(messages=history_no_call, steps=steps, started_at=started_at)
    assert guard(state) == {}


def test_guard_guard_prioritise(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 10)
    monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)
    
    started_at = time.monotonic() - 200
    steps = 10
    
    state = AgentState(messages=history_repeat, steps=steps, started_at=started_at)
    assert guard(state) == {"stop_reason": "loop"}


def test_guard_guard_ok(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 10)
    monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)
    
    started_at = time.monotonic() - 50
    steps = 9
    
    state = AgentState(messages=history_no_repeat, steps=steps, started_at=started_at)
    assert guard(state) == {}


def test_guard_guard_timeout(monkeypatch):
    monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)
    monkeypatch.setattr(config, "MAX_STEPS", 10)
    
    started_at = time.monotonic() - 200
    
    state = AgentState(messages=history_no_repeat, steps=5, started_at=started_at)
    assert guard(state) == {"stop_reason": "timeout"}


def test_guard_guard_maxsteps(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 10)
    monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)
    
    started_at = time.monotonic() - 50
    
    state = AgentState(messages=history_no_repeat, steps=10, started_at=started_at)
    assert guard(state) == {"stop_reason": "step_limit"}


def test_guard_guard_maxsteps_timeout(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS", 10)
    monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 100)
    
    started_at = time.monotonic() - 200
    
    state = AgentState(messages=history_no_repeat, steps=10, started_at=started_at)
    assert guard(state) == {"stop_reason": "timeout"}


@pytest.mark.parametrize(
    "stop_reason, messages, expected",
    [
        ("loop", history_repeat, "respond"),
        (None, history_no_repeat, "tools"),
        (None, history_no_call, "respond"),
    ]
)
def test_route(stop_reason, messages, expected):
    state = AgentState(messages=messages, stop_reason=stop_reason)
    assert route(state) == expected

@pytest.mark.parametrize(
    "stop_reason, messages, expected",
    [
        ("loop", history_no_repeat, "loop"),
        (None, history_no_call, "sample content"),
    ]
)
def test_respond(stop_reason, messages, expected):
    state = AgentState(messages=messages, stop_reason=stop_reason)
    answer = respond(state)

    assert isinstance(answer["messages"][0], AIMessage)
    assert expected in answer["messages"][0].content
