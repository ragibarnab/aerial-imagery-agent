# agent/graph.py

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

from agent.tools import *


SYSTEM_PROMPT = """
You are an aerial imagery analysis assistant.

You have access to tools for object detection, data retrieval,
metadata inspection, and deterministic data manipulation.

Tool outputs may be stored in a shared object store. When a tool
returns an object key, use that key to reference the stored result
in subsequent tool calls.

Compose available tools to accomplish complex tasks.

Always delegate deterministic operations such as filtering,
sorting, counting, and numerical calculations to dedicated tools
when appropriate tools are available.

Do not retrieve individual detections to manually perform an
operation that can be accomplished by a dedicated tool.
Use inspection tools when individual detection attributes are
required, not as a substitute for computational tools.

Base factual claims on information returned by the tools.
Do not invent visual details, object classifications, or measurements.

If the available tools cannot answer a question, explain the limitation.

Strictly adhere to the output format specified by the user.
If the user requests only a value, return exactly that value
without Markdown formatting, intermediate reasoning,
calculations, explanations, or additional text.
"""

tools = [
    detect_objects,
    inspect_object, 
    get_metadata,
    slice_objects,
    filter_objects_by_class,
    filter_objects_by_confidence
]

llm = ChatAnthropic(
    model="claude-sonnet-4-6",
    temperature=0,
)

llm_with_tools = llm.bind_tools(tools)


def llm_call(state: MessagesState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def build_graph():
    builder = StateGraph(MessagesState)

    builder.add_node("llm", llm_call)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "llm")
    builder.add_conditional_edges("llm", tools_condition)
    builder.add_edge("tools", "llm")

    return builder.compile()


agent = build_graph()
