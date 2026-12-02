from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from vi_text import normalize_text, split_sentences


_PROFILE_KEYS = frozenset(PROFILE_FIELDS)
_PROFILE_LINE = re.compile(r"^\s*[-*]\s*([a-z_]+)\s*:\s*(.*?)\s*$")


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B with per-user persistent profile and compact thread memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_memory_keys: dict[str, set[str]] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route required lab behavior through the deterministic offline path."""
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_memory_keys.get(thread_id, set())
        return sum(self.compact_memory.compaction_count(key) for key in keys)

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        return f"{len(user_id)}:{user_id}{thread_id}"

    def _read_profile_facts(self, user_id: str) -> dict[str, str]:
        facts: dict[str, str] = {}
        for line in self.profile_store.read_text(user_id).splitlines():
            match = _PROFILE_LINE.match(line)
            if match and match.group(1) in _PROFILE_KEYS and match.group(2):
                facts[match.group(1)] = normalize_text(match.group(2))
        return facts

    def _upsert_profile(self, user_id: str, updates: dict[str, str]) -> None:
        if not updates:
            return

        current = self.profile_store.read_text(user_id)
        lines = current.splitlines()
        written: set[str] = set()
        result: list[str] = []

        for line in lines:
            match = _PROFILE_LINE.match(line)
            key = match.group(1) if match else None
            if key not in updates:
                result.append(line)
            elif key not in written:
                result.append(f"- {key}: {normalize_text(updates[key])}")
                written.add(key)

        if result and result[-1].strip():
            result.append("")
        for key in PROFILE_FIELDS:
            if key in updates and key not in written:
                result.append(f"- {key}: {normalize_text(updates[key])}")

        self.profile_store.write_text(user_id, "\n".join(result).rstrip() + "\n")

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        normalized_message = normalize_text(message)
        updates: dict[str, str] = {}
        for sentence in split_sentences(normalized_message):
            updates.update(extract_profile_updates(sentence))
        self._upsert_profile(user_id, updates)

        memory_key = self._memory_key(user_id, thread_id)
        self._thread_memory_keys.setdefault(thread_id, set()).add(memory_key)
        self.compact_memory.append(memory_key, "user", normalized_message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, memory_key)
        response = self._offline_response(user_id, memory_key, normalized_message)
        self.compact_memory.append(memory_key, "assistant", response)

        self.thread_tokens[thread_id] = self.token_usage(thread_id) + (
            estimate_tokens(normalized_message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens

        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(thread_id)
        messages = context.get("messages", [])
        if not isinstance(messages, list):
            raise TypeError("compact memory context messages must be a list")
        message_text = "\n".join(
            str(item.get("content", ""))
            for item in messages
            if isinstance(item, dict)
        )
        summary = str(context.get("summary", ""))
        profile = self.profile_store.read_text(user_id)
        return (
            estimate_tokens(profile)
            + estimate_tokens(summary)
            + estimate_tokens(message_text)
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self._read_profile_facts(user_id)

        # Use the current thread as short-term fallback, without allowing it to
        # override persistent facts such as a corrected location or profession.
        context = self.compact_memory.context(thread_id)
        thread_facts: dict[str, str] = {}
        summary = str(context.get("summary", ""))
        for sentence in split_sentences(summary):
            thread_facts.update(extract_profile_updates(sentence))
        messages = context.get("messages", [])
        if isinstance(messages, list):
            for item in messages:
                if not isinstance(item, dict) or item.get("role") != "user":
                    continue
                for sentence in split_sentences(str(item.get("content", ""))):
                    thread_facts.update(extract_profile_updates(sentence))
        for key, value in thread_facts.items():
            facts.setdefault(key, value)

        query = unicodedata.normalize("NFC", message).casefold()
        requested: list[tuple[str, tuple[str, ...]]] = [
            ("name", ("tên",)),
            ("location", ("ở đâu", "nơi ở", "đang sống", "đang ở", "sống ở")),
            ("profession", ("nghề", "công việc", "làm gì")),
            ("response_style", ("style", "kiểu trả lời", "trả lời như thế nào")),
            ("favorite_drink", ("đồ uống", "uống gì")),
            ("favorite_food", ("món ăn", "ăn gì")),
            ("pet", ("nuôi con gì", "thú cưng", "con gì")),
            ("interests", ("quan tâm", "thích gì", "sở thích")),
        ]
        matched = [
            (PROFILE_FIELDS[key], facts[key])
            for key, triggers in requested
            if key in facts and any(trigger in query for trigger in triggers)
        ]
        if matched:
            return "Mình nhớ: " + "; ".join(
                f"{label.lower()} là {value}" for label, value in matched
            ) + "."

        if any(trigger in query for _, triggers in requested for trigger in triggers):
            return "Mình chưa thấy thông tin đó trong hồ sơ hoặc cuộc trò chuyện này."
        return "Mình đã ghi nhận nội dung bạn vừa chia sẻ."

    def _maybe_build_langchain_agent(self):
        """Live mode is optional and is outside the required CP3 implementation."""
        return None
