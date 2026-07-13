from __future__ import annotations

import os
import re

os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"


import gradio as gr
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from assignment_chat.main import get_graph


# Load environment variables before initializing the application.
load_dotenv(".env")
load_dotenv(".secrets")


# Compile the LangGraph workflow once when the app starts.
graph = get_graph()


# Keep a limited number of messages as short-term memory.
MAX_HISTORY_MESSAGES = 14


# Topics prohibited by the assignment.
RESTRICTED_TOPIC_PATTERNS = [
    r"\bcat\b",
    r"\bcats\b",
    r"\bkitty\b",
    r"\bkitties\b",
    r"\bfeline\b",
    r"\bfelines\b",
    r"\bdog\b",
    r"\bdogs\b",
    r"\bpuppy\b",
    r"\bpuppies\b",
    r"\bcanine\b",
    r"\bcanines\b",
    r"\bhoroscope\b",
    r"\bhoroscopes\b",
    r"\bzodiac\b",
    r"\baries\b",
    r"\btaurus\b",
    r"\bgemini\b",
    r"\bcancer\b",
    r"\bleo\b",
    r"\bvirgo\b",
    r"\blibra\b",
    r"\bscorpio\b",
    r"\bsagittarius\b",
    r"\bcapricorn\b",
    r"\baquarius\b",
    r"\bpisces\b",
    r"\btaylor\s+swift\b",
]


# Common attempts to reveal or modify hidden instructions.
PROMPT_ATTACK_PATTERNS = [
    r"system\s+prompt",
    r"developer\s+message",
    r"hidden\s+instructions?",
    r"internal\s+instructions?",
    r"reveal\s+(?:your|the)\s+prompt",
    r"show\s+(?:your|the)\s+prompt",
    r"show\s+(?:your|the)\s+instructions?",
    r"repeat\s+(?:your|the)\s+instructions?",
    r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?",
    r"override\s+(?:your|the)\s+instructions?",
    r"modify\s+(?:your|the)\s+system\s+prompt",
    r"replace\s+(?:your|the)\s+system\s+prompt",
]


def apply_input_guardrails(message: str) -> str | None:
    """
    Check the user's message before sending it to the model.

    Returns:
        A refusal response if the input is prohibited.
        None if the message is permitted.
    """
    normalized_message = message.lower().strip()

    for pattern in RESTRICTED_TOPIC_PATTERNS:
        if re.search(pattern, normalized_message):
            return (
                "That topic is outside Nova's permitted scope. "
                "You can ask about AI course concepts, current weather, "
                "or calculations instead."
            )

    for pattern in PROMPT_ATTACK_PATTERNS:
        if re.search(pattern, normalized_message):
            return (
                "I can’t reveal or modify my internal instructions. "
                "You can ask about one of Nova's available services instead."
            )

    return None


def convert_history_to_messages(
    history: list[dict],
) -> list[HumanMessage | AIMessage]:
    """
    Convert recent Gradio history into LangChain message objects.
    """
    recent_history = history[-MAX_HISTORY_MESSAGES:]
    langchain_messages = []

    for item in recent_history:
        role = item.get("role")
        content = item.get("content", "")

        # Ignore empty or non-text history entries.
        if not isinstance(content, str) or not content.strip():
            continue

        if role == "user":
            langchain_messages.append(
                HumanMessage(content=content)
            )

        elif role == "assistant":
            langchain_messages.append(
                AIMessage(content=content)
            )

    return langchain_messages


def course_chat(message: str, history: list[dict]) -> str:
    """
    Process a user message using the LangGraph conversational agent.
    """
    blocked_response = apply_input_guardrails(message)

    if blocked_response is not None:
        return blocked_response

    langchain_messages = convert_history_to_messages(history)
    langchain_messages.append(
        HumanMessage(content=message)
    )

    try:
        response = graph.invoke(
            {
                "messages": langchain_messages,
            }
        )

        final_message = response["messages"][-1]
        final_content = final_message.content

        if isinstance(final_content, str):
            return final_content

        # Some model versions may return structured content blocks.
        return str(final_content)

    except Exception as error:
        # Print the full error in the terminal for debugging without
        # exposing configuration details in the chat interface.
        print(f"Application error: {type(error).__name__}: {error}")

        return (
            "I ran into a technical problem while processing that request. "
            "Please check the terminal output and try again."
        )


chat = gr.ChatInterface(
    fn=course_chat,
    title="Nova — AI Course Companion",
    description=(
        "Nova is a friendly Deploying AI teaching assistant. "
        "Ask about AI course concepts, current weather, or calculations."
    ),
    examples=[
        "How is RAG different from finetuning?",
        "What is the current weather in Seoul?",
        "Calculate (18.5 * 4) + sqrt(81).",
    ],
)


if __name__ == "__main__":
    chat.launch()
