from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Load and minimally validate a benchmark conversation file."""
    with Path(path).open("r", encoding="utf-8") as file:
        conversations = json.load(file)
    if not isinstance(conversations, list):
        raise ValueError(f"Expected a list of conversations in {path}")
    for index, conversation in enumerate(conversations):
        if not isinstance(conversation, dict):
            raise ValueError(f"Conversation {index} in {path} is not an object")
        if not isinstance(conversation.get("user_id"), str):
            raise ValueError(f"Conversation {index} in {path} has no valid user_id")
        if not isinstance(conversation.get("turns"), list):
            raise ValueError(f"Conversation {index} in {path} has no turns list")
        if not isinstance(conversation.get("recall_questions"), list):
            raise ValueError(f"Conversation {index} in {path} has no recall_questions list")
    return conversations


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """Score each recall response as 0, 0.5, or 1 using normalized substring match."""
    if not expected:
        return 0.0
    normalized_answer = _normalized(answer)
    matched = sum(1 for item in expected if _normalized(str(item)) in normalized_answer)
    if matched == len(expected):
        return 1.0
    if matched:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """A transparent 0–5 offline proxy based on expected-fact coverage."""
    return 5.0 * recall_points(answer, expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Run conversations and fresh-thread recall turns, accounting across all threads."""
    del config  # State isolation is owned by the caller when constructing the agent.

    users = {str(conversation["user_id"]) for conversation in conversations}
    memory_before = {user: agent.memory_file_size(user) for user in users}
    touched_threads: set[str] = set()
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conversation_index, conversation in enumerate(conversations):
        user_id = str(conversation["user_id"])
        conversation_id = str(conversation.get("id", conversation_index))
        training_thread = f"training:{conversation_index}:{conversation_id}:{user_id}"

        for message in conversation["turns"]:
            if not isinstance(message, str):
                raise ValueError(f"Conversation {conversation_id} contains a non-string turn")
            agent.reply(user_id, training_thread, message)
            touched_threads.add(training_thread)

        # Recall is measured immediately after its source conversation. Each
        # question gets an isolated thread so it tests persistent cross-session memory.
        for question_index, recall in enumerate(conversation["recall_questions"]):
            if not isinstance(recall, dict) or not isinstance(recall.get("question"), str):
                raise ValueError(f"Conversation {conversation_id} contains an invalid recall question")
            expected = recall.get("expected_contains", [])
            if not isinstance(expected, list) or not all(isinstance(item, str) for item in expected):
                raise ValueError(f"Conversation {conversation_id} has invalid expected_contains")

            recall_thread = f"recall:{conversation_index}:{question_index}:{conversation_id}:{user_id}"
            result = agent.reply(user_id, recall_thread, recall["question"])
            answer = result.get("response")
            if not isinstance(answer, str):
                raise TypeError("Agent reply must contain a string response")
            touched_threads.add(recall_thread)

            score = recall_points(answer, expected)
            recall_scores.append(score)
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens = sum(agent.token_usage(thread) for thread in touched_threads)
    prompt_tokens = sum(agent.prompt_token_usage(thread) for thread in touched_threads)
    compactions = sum(agent.compaction_count(thread) for thread in touched_threads)
    memory_after = {user: agent.memory_file_size(user) for user in users}

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=sum(memory_after[user] - memory_before[user] for user in users),
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark results as a Markdown table."""
    headers = (
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    )
    output = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        output.append(
            "| "
            + " | ".join(
                (
                    row.agent_name,
                    str(row.agent_tokens_only),
                    str(row.prompt_tokens_processed),
                    f"{row.recall_score:.3f}",
                    f"{row.response_quality:.2f}",
                    str(row.memory_growth_bytes),
                    str(row.compactions),
                )
            )
            + " |"
        )
    return "\n".join(output)


def _run_suite(title: str, conversations: list[dict[str, Any]], config) -> None:
    print(f"\n## {title}\n")
    with tempfile.TemporaryDirectory(prefix="day18-memory-benchmark-") as temp_dir:
        rows: list[BenchmarkRow] = []
        for agent_name, agent_type in (
            ("Baseline", BaselineAgent),
            ("Advanced", AdvancedAgent),
        ):
            state_dir = Path(temp_dir) / agent_name.casefold()
            suite_config = replace(config, state_dir=state_dir)
            suite_config.state_dir.mkdir(parents=True, exist_ok=True)
            agent = agent_type(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(agent_name, agent, conversations, suite_config))
        print(format_rows(rows))


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")
    _run_suite("Standard benchmark", standard, config)
    _run_suite("Long-context stress benchmark", stress, config)


if __name__ == "__main__":
    main()
