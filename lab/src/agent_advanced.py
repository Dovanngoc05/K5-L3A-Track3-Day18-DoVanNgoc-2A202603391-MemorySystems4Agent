from __future__ import annotations

import re
import json
import math
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model, message_text
from vi_text import normalize_text, split_sentences


_PROFILE_KEYS = frozenset(PROFILE_FIELDS)
_PROFILE_LINE = re.compile(r"^\s*[-*]\s*([a-z_]+)\s*:\s*(.*?)\s*$")
_PROFILE_DECAY_HALF_LIFE_DAYS = 90.0
_LIVE_SYSTEM_PREFIX = (
    "You are a helpful assistant. Use the user profile and conversation context "
    "below for personalization. If information is missing, say so; do not invent facts."
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B with per-user persistent profile and compact thread memory."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self._clock = clock or time.time
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_memory_keys: dict[str, set[str]] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to configured live model or deterministic offline behavior."""
        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        path = self._metadata_path(user_id)
        metadata_size = path.stat().st_size if path.exists() else 0
        return self.profile_store.file_size(user_id) + metadata_size

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_memory_keys.get(thread_id, set())
        return sum(self.compact_memory.compaction_count(key) for key in keys)

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        return f"{len(user_id)}:{user_id}{thread_id}"

    def _metadata_path(self, user_id: str) -> Path:
        return self.profile_store.path_for(user_id).with_name("MemoryMeta.json")

    @staticmethod
    def _parse_profile_facts(profile_text: str) -> dict[str, str]:
        facts: dict[str, str] = {}
        for line in profile_text.splitlines():
            match = _PROFILE_LINE.match(line)
            if match and match.group(1) in _PROFILE_KEYS and match.group(2):
                facts[match.group(1)] = normalize_text(match.group(2))
        return facts

    def _load_metadata(
        self,
        user_id: str,
        facts: dict[str, str],
        now: float,
    ) -> dict[str, dict[str, float | int]]:
        path = self._metadata_path(user_id)
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not isinstance(raw.get("facts"), dict):
                raise ValueError(f"Invalid profile metadata in {path}")
            metadata: dict[str, dict[str, float | int]] = {}
            for key, entry in raw["facts"].items():
                if key not in _PROFILE_KEYS or not isinstance(entry, dict):
                    continue
                try:
                    confidence = float(entry["confidence"])
                    updated_at = float(entry["updated_at"])
                    confirmations = int(entry["confirmations"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"Invalid metadata for profile field {key!r}") from error
                if not 0 <= confidence <= 1 or confirmations < 1:
                    raise ValueError(f"Invalid metadata values for profile field {key!r}")
                metadata[key] = {
                    "confidence": confidence,
                    "updated_at": updated_at,
                    "confirmations": confirmations,
                }
        else:
            # Existing human-written profiles predate metadata and start as fresh,
            # explicit facts rather than being decayed immediately.
            metadata = {
                key: {"confidence": 0.95, "updated_at": now, "confirmations": 1}
                for key in facts
            }
        return metadata

    def _effective_confidence(self, entry: dict[str, float | int], now: float) -> float:
        age_days = max(0.0, now - float(entry["updated_at"])) / 86400
        confirmations = max(1, int(entry["confirmations"]))
        reinforcement = 1.0 + math.log2(confirmations)
        return float(entry["confidence"]) * (0.5 ** (
            age_days / (_PROFILE_DECAY_HALF_LIFE_DAYS * reinforcement)
        ))

    def _read_profile_facts(self, user_id: str) -> dict[str, str]:
        facts = self._parse_profile_facts(self.profile_store.read_text(user_id))
        now = float(int(self._clock()))
        metadata = self._load_metadata(user_id, facts, now)
        threshold = self.config.confidence_threshold
        return {
            key: value
            for key, value in facts.items()
            if key in metadata and self._effective_confidence(metadata[key], now) >= threshold
        }

    def _profile_for_prompt(self, user_id: str) -> str:
        raw_profile = self.profile_store.read_text(user_id)
        effective = self._read_profile_facts(user_id)
        output: list[str] = []
        for line in raw_profile.splitlines():
            match = _PROFILE_LINE.match(line)
            if not match or match.group(1) not in _PROFILE_KEYS:
                output.append(line)
            elif match.group(1) in effective:
                output.append(f"- {match.group(1)}: {effective[match.group(1)]}")
        return "\n".join(output)

    def _upsert_profile(
        self,
        user_id: str,
        updates: dict[str, tuple[str, float]],
    ) -> None:
        if not updates:
            return

        current_text = self.profile_store.read_text(user_id)
        current_facts = self._parse_profile_facts(current_text)
        now = float(int(self._clock()))
        metadata = self._load_metadata(user_id, current_facts, now)
        accepted = {
            key: (normalize_text(value), float(confidence))
            for key, (value, confidence) in updates.items()
            if key in _PROFILE_KEYS
            and 0 <= float(confidence) <= 1
            and float(confidence) >= self.config.confidence_threshold
        }
        if not accepted:
            return

        lines = current_text.splitlines()
        written: set[str] = set()
        result: list[str] = []

        for line in lines:
            match = _PROFILE_LINE.match(line)
            key = match.group(1) if match else None
            if key not in accepted:
                result.append(line)
            elif key not in written:
                result.append(f"- {key}: {accepted[key][0]}")
                written.add(key)

        if result and result[-1].strip():
            result.append("")
        for key in PROFILE_FIELDS:
            if key in accepted and key not in written:
                result.append(f"- {key}: {accepted[key][0]}")

        for key, (value, confidence) in accepted.items():
            previous = metadata.get(key)
            if current_facts.get(key) == value and previous:
                confirmations = int(previous["confirmations"]) + 1
                confidence = max(confidence, float(previous["confidence"]))
            else:
                confirmations = 1
            metadata[key] = {
                "confidence": confidence,
                "updated_at": now,
                "confirmations": confirmations,
            }

        self.profile_store.write_text(user_id, "\n".join(result).rstrip() + "\n")
        metadata_path = self._metadata_path(user_id)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(
            json.dumps({"facts": metadata}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        normalized_message = normalize_text(message)
        updates: dict[str, tuple[str, float]] = {}
        for sentence in split_sentences(normalized_message):
            updates.update(extract_profile_updates_with_confidence(sentence))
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

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        normalized_message = normalize_text(message)
        updates: dict[str, tuple[str, float]] = {}
        for sentence in split_sentences(normalized_message):
            updates.update(extract_profile_updates_with_confidence(sentence))
        self._upsert_profile(user_id, updates)

        memory_key = self._memory_key(user_id, thread_id)
        self._thread_memory_keys.setdefault(thread_id, set()).add(memory_key)
        self.compact_memory.append(memory_key, "user", normalized_message)

        context = self.compact_memory.context(memory_key)
        profile = self._profile_for_prompt(user_id)
        summary = str(context.get("summary", ""))
        system_parts = [_LIVE_SYSTEM_PREFIX]
        if profile:
            system_parts.append(f"User profile:\n{profile}")
        if summary:
            system_parts.append(f"Conversation summary:\n{summary}")
        model_messages: list[tuple[str, str]] = [("system", "\n\n".join(system_parts))]
        history = context.get("messages", [])
        if not isinstance(history, list):
            raise TypeError("compact memory context messages must be a list")
        model_messages.extend(
            (str(item["role"]), str(item["content"]))
            for item in history
            if isinstance(item, dict) and item.get("role") in {"user", "assistant"}
        )

        prompt_tokens = sum(estimate_tokens(content) for _, content in model_messages)
        result = self.langchain_agent.invoke(model_messages)
        response = normalize_text(message_text(result))
        if not response:
            raise ValueError("Live chat model returned an empty response")
        self.compact_memory.append(memory_key, "assistant", response)

        self.thread_tokens[thread_id] = self.token_usage(thread_id) + (
            estimate_tokens(normalized_message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        usage = getattr(result, "usage_metadata", None)
        output: dict[str, Any] = {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "mode": "live",
        }
        if isinstance(usage, dict):
            output["provider_usage"] = {
                key: int(usage[key])
                for key in ("input_tokens", "output_tokens", "total_tokens")
                if key in usage
            }
        return output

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
        profile = self._profile_for_prompt(user_id)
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
        """Build the configured live chat model; imports remain lazy."""
        return build_chat_model(self.config.model)
