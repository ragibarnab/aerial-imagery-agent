
# main.py

import argparse

from langchain_core.messages import SystemMessage, HumanMessage
from agent.graph import agent, SYSTEM_PROMPT


def run_agent(image_path: str, question: str):
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"Image path: {image_path}\n\n{question}"
        ),
    ]

    result = agent.invoke(
        {"messages": messages},
        config={"recursion_limit": 15},
    )

    return result


def print_trace(result):
    print("\n========== AGENT TRACE ==========\n")

    for message in result["messages"]:
        print(f"[{message.type.upper()}]")

        if getattr(message, "tool_calls", None):
            for call in message.tool_calls:
                print(f"Tool: {call['name']}")
                print(f"Arguments: {call['args']}")

        if message.type == "tool":
            print(f"Tool result: {message.content}")

        elif message.content and not getattr(message, "tool_calls", None):
            print(message.content)

        print()


def main():
    parser = argparse.ArgumentParser(
        description="Aerial imagery analysis agent"
    )

    parser.add_argument(
        "image_path",
        help="Path to a DOTA aerial image",
    )

    parser.add_argument(
        "--question",
        default=(
            "Detect the objects in this image, then inspect "
            "the detection result and report the classes, "
            "confidence scores, and coordinates of the first "
            "five detections."
        ),
    )

    args = parser.parse_args()

    result = run_agent(args.image_path, args.question)
    print_trace(result)


if __name__ == "__main__":
    main()
