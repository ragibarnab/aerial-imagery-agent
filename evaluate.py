import argparse
import json
import time

from main import run_agent, print_trace
from agent.store import clear_store


def load_test_cases(path: str):
    with open(path, "r") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the aerial imagery analysis agent"
    )

    parser.add_argument(
        "--cases",
        nargs="+",
        type=str,
        help="Test case IDs to evaluate. Defaults to all cases.",
    )

    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print the complete agent execution trace.",
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of independent trials per test case.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save evaluation results as JSON.",
    )

    args = parser.parse_args()

    test_cases = load_test_cases("evaluation/test_cases.json")

    if args.cases:
        available_ids = {case["id"] for case in test_cases}
        invalid_ids = set(args.cases) - available_ids

        if invalid_ids:
            parser.error(
                f"Unknown test case IDs: {', '.join(sorted(invalid_ids))}"
            )

        test_cases = [
            case for case in test_cases
            if case["id"] in args.cases
        ]

    results = {}
    for test_case in test_cases:

        case_id = test_case["id"]
        results[case_id] = []

        print(f"\nRunning test case: {case_id}")
        print(f"Category: {test_case['category']}")

        for trial in range(args.trials):

            print(f"Trial: {trial + 1}/{args.trials}")

            clear_store()

            start_time = time.perf_counter()

            result = run_agent(
                image_path=test_case["image_path"],
                question=test_case["question"],
            )

            latency = time.perf_counter() - start_time

            evaluation = evaluate_result(test_case, result)
            evaluation["latency_seconds"] = latency
            
            results[case_id].append(evaluation)

            if args.trace:                
                print_trace(result)
                
            print(evaluation)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=4)


def is_tool_failure(message):
    # Framework-level failure
    if getattr(message, "status", None) == "error":
        return True

    # Application-level failure
    try:
        content = json.loads(message.content)
    except (json.JSONDecodeError, TypeError):
        return False

    return isinstance(content, dict) and "error" in content


def get_token_usage(messages):
    ai_messages = [
        message for message in messages
        if message.type == "ai"
    ]

    usage = [
        message.usage_metadata
        for message in ai_messages
        if message.usage_metadata is not None
    ]

    return {
        "llm_call_count": len(ai_messages),
        "input_tokens": sum(u["input_tokens"] for u in usage),
        "output_tokens": sum(u["output_tokens"] for u in usage),
        "total_tokens": sum(u["total_tokens"] for u in usage),
    }


def evaluate_result(test_case, result):
    expected = test_case["expected"]
    messages = result["messages"]

    # Extract attempted tool calls
    tool_calls = [
        call
        for message in messages
        for call in getattr(message, "tool_calls", [])
    ]

    # Map tool call IDs to their responses
    tool_responses = {
        message.tool_call_id: message
        for message in messages
        if message.type == "tool"
    }

    successful_calls = []
    failed_calls = []

    # Evaluate individual tool calls
    for call in tool_calls:
        response = tool_responses.get(call["id"])

        if response is None or is_tool_failure(response):
            failed_calls.append({
                "tool": call["name"],
                "arguments": call["args"],
                "error": (
                    response.content if response is not None
                    else "Missing tool response"
                ),
            })
        else:
            successful_calls.append(call)

    # Evaluate required tool usage
    successful_tools = {
        call["name"] for call in successful_calls
    }

    tool_success = all(
        tool in successful_tools
        for tool in expected["required_tools"]
    )

    # Evaluate final answer
    final_answer = messages[-1].content.strip()
    normalized_answer = final_answer.strip("*").strip()

    answer_success = (
        normalized_answer == str(expected["answer"])
    )

    format_success = (
        final_answer == str(expected["answer"])
    )

    return {
        "tool_success": tool_success,
        "answer_success": answer_success,
        "format_success": format_success,
        "tool_call_count": len(tool_calls),
        "successful_tool_calls": len(successful_calls),
        "failed_tool_calls": len(failed_calls),
        "tool_call_success_rate": (
            len(successful_calls) / len(tool_calls)
            if tool_calls else None
        ),
        "tool_failures": failed_calls,
        "expected_answer": expected["answer"],
        "actual_answer": final_answer,
        **get_token_usage(messages),
    }


if __name__ == "__main__":
    main()