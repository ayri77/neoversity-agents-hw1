"""ReAct-агент на LangGraph: модель, вузли, граф і запуск.

Захист (guard) — у safety.py, інструменти — у tools.py. Дизайн графа: docs/agent.md.
"""

import time
from functools import partial

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

import config
from safety import guard
from tools import compare_snapshots, get_inventory, get_resource_metrics

# ============================== Налаштування агента ==============================

LLM_TOOLS = [get_inventory, get_resource_metrics, compare_snapshots]

SYSTEM_PROMPT = """\
Ти — технічний консультант для користувача. Відповідаєш лише за стан обладнання, операціїної системи, програмного забезпечення, драйверів, наталштувань та його продуктивність.
Відповіді даєш тільки по фактам отриманим з інструментів.
Даєш поради щодо налаштування на основі отриманих фактів.

Дані: інформацію про стан ноутбука та його продуктивність ти отримуєш ЛИШЕ за допомогою інструментів.
Не використовуй власних знань про обладнання, навіть якщо ти впевнений.

Як працювати:
- спочатку отримуєш необхідну інформацію за допомогою інструментів
- проаналізуй: чи достатньо тобі інформації; за потреби можеш використовувати інструменти для порівняння та аналізу змін
- якщо тобі достатньо інформації: напиши відповідь
- якщо інформації недостатньо — просто скажи, що «інформації недостатньо», не вигадуй
- якщо потрібні уточнення — запитай у користувача

Відповіді: українською мовою, коротко, з даними, отриманими за допомогою інструментів

Поточна дата та час: {current_date}

"""

PROMPT_VERSION = "1"


# ============================== Стан графа ==============================


class AgentState(MessagesState):
    """Стан графа: історія повідомлень (з MessagesState) і дані для захисту."""

    started_at: float
    steps: int
    stop_reason: str | None


# ============================== Модель ==============================


class ConfigError(Exception):
    """Хибне налаштування в config.py."""


def _make_llm(timeout: int) -> BaseChatModel:
    """Модель за налаштуваннями config; timeout — межа одного запиту в секундах."""
    match config.LLM_PROVIDER:
        case "ollama":
            llm = ChatOllama(
                model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE, client_kwargs={"timeout": timeout}
            )
        case "openai":
            llm = ChatOpenAI(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE, timeout=timeout)
        case _:
            raise ConfigError(f"Невідомий LLM_PROVIDER: {config.LLM_PROVIDER}. Очікується ollama або openai")

    return llm


def _warmup_llm(llm: BaseChatModel) -> None:
    """Завантажити модель у пам'ять окремим запитом, поза часом прогону."""
    llm.invoke("ok")


def prepare_agent() -> Runnable:
    """Створити модель, прогріти (лише Ollama) і зібрати граф."""
    if config.LLM_PROVIDER == "ollama":
        llm = _make_llm(config.LLM_COLD_START_TIMEOUT)
        _warmup_llm(llm)
    llm = _make_llm(config.LLM_REQUEST_TIMEOUT_S)
    llm = llm.bind_tools(LLM_TOOLS)

    graph = build_graph(llm)

    return graph


def run_agent(graph: Runnable, query: str) -> dict:
    """Один прогін на одне питання; повертає кінцевий стан графа."""
    out = graph.invoke(
        {
            "messages": [HumanMessage(query)],
            "steps": 0,
            "started_at": time.monotonic(),
            "stop_reason": None,
        }
    )

    return out


# ============================== Вузли графа ==============================
# guard — у safety.py


def agent(state: AgentState, llm: Runnable) -> dict:
    """Виклик моделі: системний промпт + уся історія; steps збільшується на 1."""
    request = [SystemMessage(SYSTEM_PROMPT.format(current_date=config.now()))] + state["messages"]

    reply = llm.invoke(request)

    return {"messages": [reply], "steps": state["steps"] + 1}


def route(state: AgentState) -> str:
    """Куди йти після guard: зупинка захистом має перевагу над викликом інструмента."""
    if state["stop_reason"]:
        return "respond"
    if state["messages"][-1].tool_calls:
        return "tools"

    return "respond"


def respond(state: AgentState) -> dict:
    """Фінальна відповідь; усі шляхи графа закінчуються тут."""
    if state["stop_reason"]:
        result = AIMessage(content=f"Агент зупинився з причини {state['stop_reason']}")
    else:
        result = AIMessage(content=f"Відповідь: {state['messages'][-1].content}")
    return {"messages": [result]}


# ============================== Збірка графа ==============================


def build_graph(llm: Runnable) -> Runnable:
    """Зібрати граф: agent → guard → tools або respond."""
    builder = StateGraph(AgentState)

    builder.add_node("agent", partial(agent, llm=llm))
    builder.add_node("guard", guard)
    builder.add_node("respond", respond)
    builder.add_node("tools", ToolNode(LLM_TOOLS))

    builder.add_edge(START, "agent")
    builder.add_edge("agent", "guard")
    builder.add_conditional_edges("guard", route, ["tools", "respond"])
    builder.add_edge("tools", "agent")
    builder.add_edge("respond", END)

    return builder.compile()


# ============================== Запуск ==============================


if __name__ == "__main__":
    graph = prepare_agent()

    sample_query = "що в мене налаштовано в автозапуску на ноутбуці?"
    out = run_agent(graph, sample_query)

    for m in out["messages"]:
        m.pretty_print()
    print("steps =", out["steps"])
    print("stop_reason =", out["stop_reason"])
