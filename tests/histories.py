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
