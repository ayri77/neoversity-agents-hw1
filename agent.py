from email import message
import time

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from tools import get_inventory, get_resource_metrics, compare_snapshots

import config

class AgentState(MessagesState):
    started_at: float
    steps: int
    stop_reason: str|None


def agent(state: AgentState):
    reply = AIMessage(
        content="",
        tool_calls= [{
            "name": "get_inventory", 
            "args": {"sections": ["startup"]},
            "id": "get_inv_1"
        }]
    )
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


def build_graph():
    
    builder = StateGraph(AgentState)
    
    builder.add_node("agent", agent)
    builder.add_node("guard", guard)
    builder.add_node("respond", respond)
    builder.add_node("tools", ToolNode([get_inventory, get_resource_metrics, compare_snapshots]))
    
    builder.add_edge(START, "agent")
    builder.add_edge("agent", "guard")
    builder.add_conditional_edges("guard", route, ["tools", "respond"])
    builder.add_edge("tools", "agent")
    builder.add_edge("respond", END)
    
    return builder.compile()

if __name__ == "__main__":

    graph = build_graph()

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

