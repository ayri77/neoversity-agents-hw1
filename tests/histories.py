"""Підроблені історії повідомлень для тестів guard, route і respond — без моделі й мережі."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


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
history_no_call = [
    HumanMessage("що в автозапуску?"),
    _ai_call("get_inventory", {"sections": ["startup"]}, "call_1"),
    ToolMessage("{}", tool_call_id="call_1"),
    AIMessage(content="sample content"),
]

# Повна історія для траєкторії: текст перед викликом, usage, два виклики в одній відповіді,
# результати у зворотному порядку, один інструмент повернув помилку.
history_full = [
    HumanMessage("що в автозапуску і як навантажений процесор?"),
    AIMessage(
        content="Потрібні автозапуск і метрики",
        tool_calls=[
            {"name": "get_inventory", "args": {"sections": ["startup"]}, "id": "call_1"},
            {"name": "get_resource_metrics", "args": {"metric": "cpu"}, "id": "call_2"},
        ],
        usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        additional_kwargs={"reasoning_content": "sample reasoning"},
    ),
    ToolMessage("хибні аргументи", name="get_resource_metrics", tool_call_id="call_2", status="error"),
    ToolMessage('{"startup": []}', name="get_inventory", tool_call_id="call_1"),
    AIMessage(content="В автозапуску порожньо"),
]

# Історія для джерел: виклики у двох відповідях моделі, результати першої — у зворотному порядку,
# останній виклик успішний, але порожній.
history_sources = [
    HumanMessage("що в автозапуску, як навантажений процесор і що змінилося?"),
    AIMessage(
        content="",
        tool_calls=[
            {"name": "get_inventory", "args": {"sections": ["startup"]}, "id": "call_1"},
            {"name": "get_resource_metrics", "args": {"metrics": ["cpu"]}, "id": "call_2"},
        ],
    ),
    ToolMessage('{"cpu": 42}', name="get_resource_metrics", tool_call_id="call_2"),
    ToolMessage('{"startup": ["Steam"]}', name="get_inventory", tool_call_id="call_1"),
    _ai_call("compare_snapshots", {"sections": ["os"]}, "call_3"),
    ToolMessage('{"sections": {}}', name="compare_snapshots", tool_call_id="call_3"),
    AIMessage(content="sample content"),
]

# Події run_agent для history_full: guard без повідомлень, у tools їх два. Час і тривалість у кожної
# події свої, щоб тест помітив, якщо вони потраплять не до того кроку.
events_full = [
    {"node": "agent", "timestamp": "t1", "duration_ms": 100, "messages": [history_full[1]]},
    {"node": "guard", "timestamp": "t2", "duration_ms": 1, "messages": []},
    {"node": "tools", "timestamp": "t3", "duration_ms": 20, "messages": history_full[2:4]},
    {"node": "respond", "timestamp": "t4", "duration_ms": 300, "messages": [history_full[4]]},
]


def make_events(messages: list) -> list[dict]:
    """Події для довільної історії: по одній на кожне повідомлення після запитання."""
    return [
        {"node": f"node_{i}", "timestamp": f"t{i}", "duration_ms": i, "messages": [message]}
        for i, message in enumerate(messages[1:], start=1)
    ]


def make_run(messages: list, stop_reason: str | None = None) -> dict:
    """Мінімальний результат _run_case: лише те, що читає save_trajectory."""
    result = {"messages": messages, "stop_reason": stop_reason, "events": make_events(messages)}
    return {"id": "sample_case", "result": result}
