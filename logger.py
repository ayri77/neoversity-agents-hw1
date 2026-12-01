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


def _trajectory_steps(messages: list, stop_reason: str | None, events: list) -> list[dict]:
    """Пронумеровані кроки траєкторії; останнє повідомлення завжди стає final."""
    # мітка часу на кожне повідомлення: у tools їх стільки ж, скільки результатів, у guard — жодної
    marks = [
        {"node": event["node"], "timestamp": event["timestamp"], "duration_ms": event["duration_ms"]}
        for event in events
        for _ in event["messages"]
    ]
    steps = []
    # [{}] — запитання користувача, його жоден вузол не створював; strict=True: якщо події розійшлися
    # з повідомленнями, краще впасти, ніж приписати час не тому кроку
    for n, (message, mark) in enumerate(zip(messages, [{}] + marks, strict=True), start=1):
        step = {"n": n, **mark}
        if n == len(messages):
            step.update(type="final", answer=message.text, stop_reason=stop_reason)
        elif isinstance(message, HumanMessage):
            step.update(type="user", query=message.content)
        elif isinstance(message, AIMessage):
            step.update(
                type="model",
                thought=message.text,  # не content: у деяких провайдерів це список блоків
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


def _case_trajectory(run: dict) -> dict:
    """Траєкторія одного кейсу для trajectory.json."""
    result = run["result"]
    return {
        "case_id": run["id"],
        "steps": _trajectory_steps(result["messages"], result["stop_reason"], result["events"]),
    }


def save_trajectories(runs: list[dict], run_id: str) -> None:
    """Записати траєкторії всіх кейсів прогону в runs/<run_id>/trajectory.json."""
    cases = [_case_trajectory(run) for run in runs]
    record = {"run_id": run_id, "cases": cases}

    path = config.RUNS_PATH / run_id / "trajectory.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
