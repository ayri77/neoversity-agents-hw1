import time
from functools import partial

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from tools import get_inventory, get_resource_metrics, compare_snapshots

import config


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

class AgentState(MessagesState):
    started_at: float
    steps: int
    stop_reason: str|None


class ConfigError(Exception):
    pass


def _make_llm(timeout: int):

    match config.LLM_PROVIDER:
        case "ollama":
            llm = ChatOllama(
                model = config.LLM_MODEL,
                temperature = config.LLM_TEMPERATURE,
                client_kwargs = {"timeout": timeout}
                )
        case "openai":
            llm = ChatOpenAI(
                model = config.LLM_MODEL,
                temperature = config.LLM_TEMPERATURE,
                timeout = timeout
            )
        case _:
            raise ConfigError(f"Невідомий LLM_PROVIDER: {config.LLM_PROVIDER}. Очікується ollama або openai")

    return llm


def _warmup_llm(llm: BaseChatModel):
    llm.invoke("ok")


def agent(state: AgentState, llm: Runnable):

    request = [SystemMessage(SYSTEM_PROMPT.format(current_date=config.now()))] + state["messages"]

    reply = llm.invoke(request)

    return {"messages": [reply], "steps": state["steps"] + 1}


def _find_repeat(messages: list) -> bool:
    tool_calls = []
    for message in messages:
        if isinstance(message, AIMessage):
            current_tool_calls = []
            for tool_call in message.tool_calls:
                if (tool_call["name"],tool_call["args"]) in tool_calls:
                    return True
                current_tool_calls.append((tool_call["name"],tool_call["args"]))
            tool_calls.extend(current_tool_calls)
    return False

def _timed_out(started_at: float) -> bool:
    return time.monotonic() - started_at > config.AGENT_TIMEOUT_S

def _steps_exceeded(steps: int) -> bool:
    return steps >= config.MAX_STEPS

def guard(state: AgentState) -> dict:

    if not state["messages"][-1].tool_calls:
        return {}
    
    if _find_repeat(state["messages"]):
        return {"stop_reason": "loop"}
   
    if _timed_out(state["started_at"]):
        return {"stop_reason": "timeout"}

    if _steps_exceeded(state["steps"]):
        return {"stop_reason": "step_limit"}
    
    return {}


def route(state: AgentState) -> str:
    if state["stop_reason"]:
        return "respond"
    if state["messages"][-1].tool_calls: 
        return "tools"
    
    return "respond"


def respond(state: AgentState) -> dict:
    if state["stop_reason"]:
        result = AIMessage(content=f"Агент зупинився з причини {state['stop_reason']}")
    else:
        result = AIMessage(content=f"Відповідь: {state['messages'][-1].content}")
    return {"messages": [result]}


def build_graph(llm: Runnable):

    builder = StateGraph(AgentState)
    
    builder.add_node("agent", partial(agent, llm = llm))
    builder.add_node("guard", guard)
    builder.add_node("respond", respond)
    builder.add_node("tools", ToolNode(LLM_TOOLS))
    
    builder.add_edge(START, "agent")
    builder.add_edge("agent", "guard")
    builder.add_conditional_edges("guard", route, ["tools", "respond"])
    builder.add_edge("tools", "agent")
    builder.add_edge("respond", END)
    
    return builder.compile()

if __name__ == "__main__":

    if config.LLM_PROVIDER == "ollama":
        llm = _make_llm(config.LLM_COLD_START_TIMEOUT)
        _warmup_llm(llm)
    llm = _make_llm(config.LLM_REQUEST_TIMEOUT_S)
    llm = llm.bind_tools(LLM_TOOLS)

    graph = build_graph(llm)

    out = graph.invoke(
        {
            "messages": [HumanMessage("що в мене налаштовано в автозапуску на ноутбуці?")],
            "steps": 0,
            "started_at": time.monotonic(),
            "stop_reason": None,
        }
    )

    for m in out["messages"]:
        m.pretty_print()
    print("steps =", out["steps"])
    print("stop_reason =", out["stop_reason"])

