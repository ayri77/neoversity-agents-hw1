"""Траєкторія кейсу: кроки user / model / tool / final з історії повідомлень.

Формат описано в docs/runner.md, розділ «Траєкторія».
"""

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import config


def _tool_result(message: ToolMessage) -> dict:
    """Поля кроку tool; call_id пов'язує результат із викликом."""
    return {
        "call_id": message.tool_call_id,
        "tool": message.name,
        "status": message.status,
        "output": message.content,
    }


def _model_calls(message: AIMessage) -> list[dict]:
    """Виклики інструментів з однієї відповіді моделі; без викликів — порожній список."""
    calls = []
    for tool_call in message.tool_calls:
        calls.append(
            {
                "id": tool_call["id"],
                "tool": tool_call["name"],
                "args": tool_call["args"],
            }
        )
    return calls


def _trajectory_steps(messages: list, stop_reason: str | None) -> list[dict]:
    """Пронумеровані кроки траєкторії; останнє повідомлення завжди стає final."""
    steps = []
    for n, message in enumerate(messages, start=1):
        step = {"n": n}
        if n == len(messages):
            step.update(type="final", answer=message.content, stop_reason=stop_reason)
        elif isinstance(message, HumanMessage):
            step.update(type="user", query=message.content)
        elif isinstance(message, AIMessage):
            step.update(
                type="model",
                thought=message.content,
                calls=_model_calls(message),
                usage=message.usage_metadata,
                reasoning=message.additional_kwargs.get("reasoning_content"),
            )
        elif isinstance(message, ToolMessage):
            step.update(type="tool", **_tool_result(message))
        else:
            raise ValueError(f"Невідома подія: {type(message).__name__}")
        steps.append(step)

    return steps


def save_trajectory(run: dict, run_id: str) -> None:
    """Записати траєкторію кейсу в runs/<run_id>/trajectories/<case_id>.json."""
    trajectory = _trajectory_steps(run["result"]["messages"], run["result"]["stop_reason"])
    record = {
        "run_id": run_id,
        "case_id": run["id"],
        "steps": trajectory,
    }

    path = config.RUNS_PATH / run_id / "trajectories" / (record["case_id"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
