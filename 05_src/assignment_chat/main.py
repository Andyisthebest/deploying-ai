from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt.tool_node import ToolNode, tools_condition

from assignment_chat.prompts import return_instructions
from assignment_chat.tools_api import get_current_weather
from assignment_chat.tools_search import search_web
from assignment_chat.tools_semantic import search_ai_course_knowledge


# Load environment variables before reading the gateway key.
load_dotenv(".env")
load_dotenv(".secrets")


# Course API Gateway settings.
API_GATEWAY_URL = (
    "https://k7uffyg03f.execute-api.us-east-1.amazonaws.com/"
    "prod/openai/v1"
)

API_GATEWAY_KEY = os.getenv("API_GATEWAY_KEY")
MODEL = os.getenv("MODEL", "gpt-4o-mini")


def validate_gateway_configuration() -> None:
    """
    Confirm that the course gateway key is available.
    """
    if (
        API_GATEWAY_KEY is None
        or not API_GATEWAY_KEY.strip()
        or API_GATEWAY_KEY.startswith("<")
    ):
        raise ValueError(
            "API_GATEWAY_KEY is missing or contains a placeholder. "
            "Add your course gateway key to the .secrets file."
        )


validate_gateway_configuration()


# Configure LangChain to use the course API Gateway.
#
# The gateway authenticates through the x-api-key header.
# A placeholder value is supplied for api_key because ChatOpenAI
# expects that argument.
chat_agent = ChatOpenAI(
    model=MODEL,
    temperature=0.3,
    base_url=API_GATEWAY_URL,
    api_key="anything",
    default_headers={
        "x-api-key": API_GATEWAY_KEY,
    },
)


# These are the three services provided by the chatbot.
tools = [
    get_current_weather,
    search_ai_course_knowledge,
    search_web,
]


# Bind all tools to the language model.
model_with_tools = chat_agent.bind_tools(tools)


# Load Nova's personality, tool rules, and guardrails.
instructions = return_instructions()


def call_model(state: MessagesState) -> dict:
    """
    Call the language model.

    The model may either:
    - answer directly; or
    - produce a structured tool call.

    LangGraph will route tool calls to the ToolNode.
    """
    response = model_with_tools.invoke(
        [
            SystemMessage(content=instructions),
            *state["messages"],
        ]
    )

    return {
        "messages": [response],
    }


def get_graph():
    """
    Build and compile the LangGraph workflow.

    Workflow:

        START
          ↓
        call_model
          ↓
        Tool requested?
          ├── No  → Finish
          └── Yes → tools → call_model
    """
    builder = StateGraph(MessagesState)

    # Model node
    builder.add_node(
        "call_model",
        call_model,
    )

    # Tool execution node
    builder.add_node(
        "tools",
        ToolNode(tools),
    )

    # Start every request by calling the model.
    builder.add_edge(
        START,
        "call_model",
    )

    # If the model requests a tool, route to ToolNode.
    # Otherwise, the graph ends.
    builder.add_conditional_edges(
        "call_model",
        tools_condition,
    )

    # After a tool runs, return its result to the model.
    builder.add_edge(
        "tools",
        "call_model",
    )

    return builder.compile()


if __name__ == "__main__":
    graph = get_graph()

    print(
        "Nova LangGraph agent compiled successfully."
    )
    print(
        f"Model: {MODEL}"
    )
    print(
        "Available tools:"
    )

    for selected_tool in tools:
        print(
            f"- {selected_tool.name}"
        )