from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    """Create isolated state and a low compaction threshold for fast tests."""
    config = load_config(tmp_path)
    config.state_dir = tmp_path / "runtime"
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.compact_threshold_tokens = 80
    config.compact_keep_messages = 2
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("user-a") == ""
    path = store.write_text("user-a", "- location: Huế và Huế")
    assert path.is_file()
    assert store.edit_text("user-a", "Huế", "Đà Nẵng") is True
    assert store.read_text("user-a") == "- location: Đà Nẵng và Huế"
    assert store.edit_text("user-a", "không có", "thay thế") is False
    assert store.read_text("user-b") == ""
    assert store.file_size("user-a") == len(store.read_text("user-a").encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    messages = [
        "Mình tên là Ngọc An.",
        *[f"Bối cảnh dài {index}. " * 25 for index in range(8)],
        "Gần đây một.",
        "Gần đây hai.",
    ]
    for message in messages:
        manager.append("thread-a", "user", message)

    context = manager.context("thread-a")
    assert manager.compaction_count("thread-a") > 0
    assert context["compactions"] == manager.compaction_count("thread-a")
    assert context["messages"] == [
        {"role": "user", "content": "Gần đây một."},
        {"role": "user", "content": "Gần đây hai."},
    ]
    assert context["summary"].strip()
    assert manager.compaction_count("thread-b") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)

    advanced.reply("person", "learn", "Mình tên là Lan Anh.")
    baseline.reply("person", "learn", "Mình tên là Lan Anh.")
    restarted_advanced = AdvancedAgent(config, force_offline=True)

    advanced_answer = restarted_advanced.reply("person", "fresh", "Mình tên gì?")["response"].casefold()
    baseline_answer = baseline.reply("person", "fresh", "Mình tên gì?")["response"].casefold()
    assert "lan anh" in advanced_answer
    assert "lan anh" not in baseline_answer
    assert restarted_advanced.memory_file_size("person") > 0
    assert baseline.memory_file_size("person") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    for index in range(24):
        message = (f"Tin kỹ thuật số {index}: bối cảnh dài của hệ thống và quyết định vận hành. " * 12)
        baseline.reply("reader", "long", message)
        advanced.reply("reader", "long", message)

    assert advanced.compaction_count("long") > 0
    assert advanced.prompt_token_usage("long") > 0
    assert advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
