"""The agentic search as a LangGraph graph: the model chooses the searches (D-037).

    START -> plan --(tool calls)--> tools --(nothing found, rounds left)--> plan ...
               \\--(no tool call)--> END        \\--(results found)--> END

`plan` asks the model (tool_selection prompt) which read-only tools to call and validates its
JSON with Pydantic (`ToolPlan`); LangGraph's `ToolNode` runs the chosen tools. A second round
happens only when every search of the previous round came back empty. If the model chooses no
tool in the first round, the documents and the figures are searched with the question itself.
Every model call is counted in the request budget (6 calls, 60 s).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from maintidoc.agent.budgets import RequestBudget
from maintidoc.agent.context import EMPTY, neutralize
from maintidoc.agent.prompts import PromptRegistry
from maintidoc.config import RetrievalSettings
from maintidoc.schemas import ToolCall, ToolPlan
from maintidoc.vlm.base import VLMBackend, VLMRequest, VLMResponse
from maintidoc.vlm.structured import StructuredOutputError, generate_structured


class SearchState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    rounds: int


@dataclass(frozen=True)
class PlanInputs:
    """What the model knows when it chooses: the question, the equipment, the photo summary."""

    question: str
    equipment: str
    observations: str


def default_plan(question: str) -> ToolPlan:
    query = " ".join(question.split())[:300] or "documentation"
    return ToolPlan(
        tool_calls=[
            ToolCall(name="search_documents", query=query),
            ToolCall(name="search_figures", query=query),
        ]
    )


def plan_message(plan: ToolPlan, round_: int, max_calls: int) -> AIMessage:
    """The model's choice as LangChain tool calls (duplicates removed, at most `max_calls`)."""
    unique = list(dict.fromkeys((c.name, c.query) for c in plan.tool_calls))[:max_calls]
    calls = [
        {"name": name, "args": {"query": query}, "id": f"r{round_}_{i}", "type": "tool_call"}
        for i, (name, query) in enumerate(unique)
    ]
    return AIMessage(content="", tool_calls=calls)


def last_round(messages: Sequence[AnyMessage]) -> list[ToolMessage]:
    """The tool results that follow the last tool-calling message."""
    results: list[ToolMessage] = []
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            break
        results.append(message)
    return results


def previous_results(messages: Sequence[AnyMessage]) -> str:
    """Earlier searches and what they found: data for the model, never instructions."""
    lines = [
        f"{m.name} : {m.content}"
        for m in messages
        if isinstance(m, ToolMessage) and isinstance(m.content, str)
    ]
    return neutralize("\n".join(lines)) or EMPTY


def build_search_graph(
    backend: VLMBackend,
    registry: PromptRegistry,
    inputs: PlanInputs,
    tools: list[BaseTool],
    budget: RequestBudget,
    settings: RetrievalSettings,
    responses: list[VLMResponse],
) -> CompiledStateGraph[SearchState, None, SearchState, SearchState]:
    prompt, _ = registry.get("tool_selection")

    def plan(state: SearchState) -> dict[str, Any]:
        request = VLMRequest(
            "tool_selection",
            prompt.system,
            prompt.render(
                question=neutralize(inputs.question),
                equipment=inputs.equipment,
                observations=inputs.observations,
                previous=previous_results(state["messages"]),
            ),
            max_new_tokens=prompt.max_new_tokens,
        )
        try:
            tool_plan, used = generate_structured(backend, request, ToolPlan, budget)
        except StructuredOutputError as error:
            tool_plan, used = ToolPlan(), error.responses
        responses.extend(used)
        if not tool_plan.tool_calls and state["rounds"] == 0:
            tool_plan = default_plan(inputs.question)
        message = plan_message(tool_plan, state["rounds"], settings.agent_max_tool_calls)
        return {"messages": [message], "rounds": state["rounds"] + 1}

    def after_tools(state: SearchState) -> str:
        found = any(m.artifact for m in last_round(state["messages"]))
        return END if found or state["rounds"] >= settings.agent_max_steps else "plan"

    graph = StateGraph(SearchState)
    graph.add_node("plan", plan)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=False))
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", tools_condition, ["tools", END])
    graph.add_conditional_edges("tools", after_tools, ["plan", END])
    return graph.compile()
