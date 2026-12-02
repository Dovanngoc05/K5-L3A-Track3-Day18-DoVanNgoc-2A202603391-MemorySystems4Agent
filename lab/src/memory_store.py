from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """TODO CP1: implement a simple token estimator.

    Example idea:
    - Strip whitespace
    - Return 0 for empty text
    - Approximate tokens from character count, e.g. len(text) / 4
    """

    stripped = normalize_text(text)
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    TODO CP1:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir).resolve()

    def path_for(self, user_id: str) -> Path:
        raw = normalize_text(str(user_id))
        if not raw or "\x00" in raw:
            raise ValueError("invalid user_id")
        if raw.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[/\\]", raw):
            raise ValueError("invalid user_id")

        parts = re.split(r"[/\\]+", raw)
        if any(part in {"", ".", ".."} for part in parts):
            raise ValueError("invalid user_id")

        ascii_text = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", ascii_text.casefold()).strip("_")
        if not slug:
            slug = "user"
        digest = hashlib.sha256(raw.casefold().encode("utf-8")).hexdigest()[:8]
        if slug != raw.casefold().strip():
            slug = f"{slug}_{digest}"

        path = (self.root_dir / slug / "User.md").resolve()
        if not path.is_relative_to(self.root_dir):
            raise ValueError("invalid user_id")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        path = self.path_for(user_id)
        if not path.exists():
            return False
        content = path.read_text(encoding="utf-8")
        if search_text not in content or search_text == replacement:
            return False
        path.write_text(content.replace(search_text, replacement, 1), encoding="utf-8")
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size


def extract_profile_updates(message: str) -> dict[str, str]:
    """Trích fact dài hạn có độ tin cậy cao từ một tin nhắn người dùng."""
    text = normalize_text(message)
    if not text or "?" in text:
        return {}

    updates: dict[str, str] = {}

    name_match = re.search(
        r"(?:mình\s+tên\s+(?:là\s*)?|tên\s+của\s+mình\s+(?:là\s*)?)"
        r"([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_-]*(?:\s+[A-Za-zÀ-ỹ0-9_-]+){0,3})",
        text,
        flags=re.IGNORECASE,
    )
    if name_match:
        name = normalize_text(name_match.group(1)).strip(" .,")
        if name and not any(x in name.casefold() for x in ("không", "gì", "là ai")):
            updates["name"] = name

    locations = find_known_locations(text)
    if locations:
        active_location = None
        marker_match = re.search(
            r"(?:giờ(?:\s+mình)?\s+đang\s+ở|chuyển\s+sang\s+sống\s+ở|"
            r"đang\s+làm\s+việc\s+ở|"
            r"mình\s+đang\s+sống\s+ở|mình\s+vẫn\s+ở|mình\s+ở|đang\s+ở|vẫn\s+ở)",
            text,
            flags=re.IGNORECASE,
        )
        if marker_match:
            tail = text[marker_match.end():]
            tail_locations = find_known_locations(tail)
            active_location = tail_locations[0][0] if tail_locations else locations[-1][0]
        if active_location:
            active_index = text.casefold().find(active_location.casefold())
            surrounding = text[max(0, active_index - 35):active_index + len(active_location) + 35].casefold()
            if not any(marker in surrounding for marker in ("chỉ là nơi", "câu đùa", "không phải nơi ở")):
                updates["location"] = active_location

    role_match = re.search(
        r"(?:chuyển\s+sang|mình\s+(?:đang\s+)?làm|nghề\s+của\s+mình\s+(?:vẫn\s+)?là|"
        r"giờ\s+(?:mình\s+)?(?:làm|chuyển\s+sang)|"
        r"nghề\s+nghiệp(?:\s+hiện\s+tại)?(?:\s+(?:là|vẫn là))?|"
        r"hiện\s+(?:làm|đang\s+làm)\s+(?:nghề\s+)?)\s*"
        r"(MLOps\s+engineer|Backend\s+engineer|[A-Za-zÀ-ỹ]+\s+engineer)",
        text,
        flags=re.IGNORECASE,
    )
    if role_match:
        updates["profession"] = normalize_text(role_match.group(1))

    style_match = re.search(
        r"(?:mình\s+muốn\s+bạn\s+trả\s+lời|trả\s+lời\s+|style(?:\s+trả\s+lời)?(?:\s+mình\s+thích)?)[^,.!?]*",
        text,
        flags=re.IGNORECASE,
    )
    if style_match:
        candidate = normalize_text(style_match.group(0)).strip()
        if any(token in candidate.casefold() for token in ("ngắn", "gọn", "bullet", "ví dụ", "trade-off", "cấu trúc")):
            updates["response_style"] = candidate

    drink_match = re.search(
        r"(?:đồ\s+uống\s+yêu\s+thích(?:\s+là)?|mình\s+(?:vẫn\s+)?uống|mình\s+thích)"
        r"\s*(?:là)?\s*([^,.!?]+)",
        text,
        flags=re.IGNORECASE,
    )
    if drink_match:
        drink = normalize_text(drink_match.group(1)).strip()
        if any(token in drink.casefold() for token in ("cà phê", "trà", "nước", "bia", "soda", "juice", "matcha")):
            updates["favorite_drink"] = drink

    food_match = re.search(r"món\s+ăn\s+yêu\s+thích(?:\s+là)?\s*([^,.!?]+)", text, flags=re.IGNORECASE)
    if food_match:
        food = normalize_text(food_match.group(1)).strip()
        if food:
            updates["favorite_food"] = food

    pet_match = re.search(
        r"(?:mình\s+nuôi|nuôi)\s+(?:một\s+)?(?:bé\s+)?(corgi|chó|mèo|thỏ)(?:\s+tên\s+([^,.!?]+))?",
        text,
        flags=re.IGNORECASE,
    )
    if pet_match:
        animal = normalize_text(pet_match.group(1)).strip()
        pet_name = normalize_text(pet_match.group(2) or "").strip()
        updates["pet"] = f"{animal} tên {pet_name}" if pet_name else animal

    interest_match = re.search(
        r"mình\s+(?:thích|quan\s+tâm(?:\s+nhiều)?\s+đến|đang\s+đọc\s+về)\s+([^,.!?]+)",
        text,
        flags=re.IGNORECASE,
    )
    if interest_match:
        interest = normalize_text(interest_match.group(1)).strip()
        if any(token in interest.casefold() for token in ("python", "ai", "rag", "agent", "memory", "mlops", "benchmark")):
            updates["interests"] = interest

    return updates


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Return extracted stable facts with a simple confidence estimate.

    Explicit statements receive higher confidence; hedged or future-oriented
    phrasing remains extractable for evaluation but should not overwrite a
    trusted profile fact under the default threshold.
    """
    updates = extract_profile_updates(message)
    if not updates:
        return {}

    folded = normalize_text(message).casefold()
    uncertain_markers = (
        "có lẽ",
        "có thể",
        "hình như",
        "chắc là",
        "đang cân nhắc",
        "dự định",
        "có khả năng",
        "tôi nghĩ",
        "mình nghĩ",
    )
    confidence = 0.45 if any(marker in folded for marker in uncertain_markers) else 0.95
    return {key: (value, confidence) for key, value in updates.items()}


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tạo summary ngắn và ưu tiên giữ stable fact qua nhiều lần compact."""
    max_items = max(1, int(max_items))
    facts: dict[str, str] = {}
    snippets: list[str] = []

    for item in messages:
        content = normalize_text(str(item.get("content", "") if isinstance(item, dict) else ""))
        if not content:
            continue

        for key, value in extract_profile_updates(content).items():
            facts[key] = value

        for sentence in split_sentences(content):
            sentence = normalize_text(sentence)
            folded = sentence.casefold()
            if not sentence or "?" in sentence:
                continue
            if any(marker in folded for marker in ("chỉ là câu đùa", "chỉ là nơi", "đừng quên")):
                continue
            if sentence not in snippets:
                snippets.append(sentence)

    lines: list[str] = []
    field_order = (
        "name", "location", "profession", "response_style", "interests",
        "favorite_drink", "favorite_food", "pet",
    )
    for key in field_order:
        if key in facts:
            lines.append(f"- {PROFILE_FIELDS[key]}: {facts[key]}")

    for snippet in snippets[:max_items]:
        line = f"- {snippet}"
        if line not in lines:
            lines.append(line)
        if len(lines) >= max_items:
            break

    return normalize_text("\n".join(lines))


@dataclass
class CompactMemoryManager:
    """Nén lịch sử theo từng thread và giữ recent messages đầy đủ."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }

        thread = self.state[thread_id]
        messages = thread["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": normalize_text(str(content))})

        keep = max(0, int(self.keep_messages))
        threshold = max(0, int(self.threshold_tokens))

        while len(messages) > keep:
            summary_text = str(thread["summary"])
            total_tokens = estimate_tokens(summary_text)
            total_tokens += sum(estimate_tokens(str(item["content"])) for item in messages)
            if total_tokens <= threshold:
                break

            compact_count = len(messages) - keep
            older = messages[:compact_count]
            messages = messages[compact_count:]
            thread["messages"] = messages

            old_summary = normalize_text(str(thread["summary"]))
            new_summary = summarize_messages(older, max_items=max(1, keep + 4))
            inherited = normalize_text(f"{old_summary}\n{new_summary}" if old_summary else new_summary)

            unique_lines: list[str] = []
            seen: set[str] = set()
            for line in inherited.splitlines():
                line = normalize_text(line)
                key = line.casefold()
                if line and key not in seen:
                    unique_lines.append(line)
                    seen.add(key)

            thread["summary"] = "\n".join(unique_lines)
            thread["compactions"] = int(thread["compactions"]) + 1

            if keep == 0:
                break

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        messages = thread["messages"]
        assert isinstance(messages, list)
        return {
            "messages": [dict(message) for message in messages],
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if thread is None:
            return 0
        return int(thread["compactions"])
