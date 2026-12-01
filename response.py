"""Фінальна відповідь агента: джерела, зібрані кодом з історії повідомлень."""

from langchain_core.messages import AIMessage, ToolMessage


def collect_sources(messages: list) -> list[dict]:
    """Успішні виклики інструментів у порядку викликів: tool, args і result дослівно.

    Виклик з помилкою або без результату (зупинив guard) — не джерело; порожній успішний — джерело.
    """
    tool_calls = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            tool_calls.extend(msg.tool_calls)

    tool_answers = [m for m in messages if isinstance(m, ToolMessage)]

    by_id = {r.tool_call_id: r for r in tool_answers}

    tool_executed = []
    for call in tool_calls:
        answer = by_id.get(call["id"])
        if answer is not None and answer.status == "success":
            tool_executed.append({"tool": call["name"], "args": call["args"], "result": answer.content})

    return tool_executed
