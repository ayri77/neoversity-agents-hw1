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


def make_run(messages: list, stop_reason: str | None = None) -> dict:
    """Мінімальний результат _run_case: лише те, що читає save_trajectory."""
    return {"id": "sample_case", "result": {"messages": messages, "stop_reason": stop_reason}}
