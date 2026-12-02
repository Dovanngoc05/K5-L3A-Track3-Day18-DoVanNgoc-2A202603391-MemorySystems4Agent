from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model, message_text
from vi_text import normalize_text, split_sentences


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: short-term conversation memory isolated by thread.

    This baseline deliberately keeps state only in this Python instance. It
    never reads or writes a persistent user profile.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return a response from the configured mode with per-turn accounting."""
        del user_id  # Baseline keys its short-term memory by thread, not user.
        if self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Store the turn, answer from this thread only, and update counters."""
        session = self.sessions.setdefault(thread_id, SessionState())
        normalized_message = normalize_text(message)
        session.messages.append({"role": "user", "content": normalized_message})

        # No system prompt is used in this offline baseline. The current user
        # message is already in messages, so it is counted exactly once.
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        response = self._offline_response(session, normalized_message)
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(normalized_message) + estimate_tokens(response)

        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """Use a configured model with this thread's messages and no user profile."""
        session = self.sessions.setdefault(thread_id, SessionState())
        normalized_message = normalize_text(message)
        session.messages.append({"role": "user", "content": normalized_message})
        model_messages = [
            (item["role"], item["content"])
            for item in session.messages
        ]
        prompt_tokens = sum(estimate_tokens(content) for _, content in model_messages)
        result = self.langchain_agent.invoke(model_messages)
        response = normalize_text(message_text(result))
        if not response:
            raise ValueError("Live chat model returned an empty response")

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(normalized_message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens

        output: dict[str, Any] = {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "mode": "live",
        }
        usage = getattr(result, "usage_metadata", None)
        if isinstance(usage, dict):
            output["provider_usage"] = {
                key: int(usage[key])
                for key in ("input_tokens", "output_tokens", "total_tokens")
                if key in usage
            }
        return output

    def _offline_response(self, session: SessionState, message: str) -> str:
        """Answer simple profile-style questions using only this thread's turns."""
        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] != "user":
                continue
            for sentence in split_sentences(item["content"]):
                facts.update(extract_profile_updates(sentence))

        query = unicodedata.normalize("NFC", message).casefold()
        requested: list[tuple[str, str, tuple[str, ...]]] = [
            ("name", "Tên", ("tên",)),
            ("location", "Nơi ở hiện tại", ("ở đâu", "nơi ở", "đang sống", "đang ở")),
            ("profession", "Nghề nghiệp hiện tại", ("nghề", "công việc", "làm gì")),
            ("response_style", "Style trả lời", ("style", "kiểu trả lời", "trả lời như thế nào")),
            ("favorite_drink", "Đồ uống yêu thích", ("đồ uống", "uống gì")),
            ("favorite_food", "Món ăn yêu thích", ("món ăn", "ăn gì")),
            ("pet", "Thú cưng", ("nuôi con gì", "thú cưng", "con gì")),
            ("interests", "Mối quan tâm", ("quan tâm", "thích gì", "sở thích")),
        ]
        matched = [
            (label, facts[key])
            for key, label, triggers in requested
            if key in facts and any(trigger in query for trigger in triggers)
        ]
        if matched:
            return "Trong cuộc trò chuyện này, " + "; ".join(
                f"{label.lower()}: {value}" for label, value in matched
            ) + "."

        if any(trigger in query for _, _, triggers in requested for trigger in triggers):
            return "Mình chưa thấy thông tin đó trong cuộc trò chuyện này."

        if re.search(r"\b(xin chào|chào bạn|hello|hi)\b", query):
            return "Chào bạn! Mình sẽ ghi nhớ nội dung trong thread này."
        return "Mình đã ghi nhận nội dung bạn vừa chia sẻ."

    def _maybe_build_langchain_agent(self):
        """Construct the configured live model; provider imports are lazy."""
        return build_chat_model(self.config.model)
