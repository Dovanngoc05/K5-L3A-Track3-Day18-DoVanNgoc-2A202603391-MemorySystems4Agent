from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


def _config(tmp_path):
    config = load_config(tmp_path)
    config.state_dir = tmp_path / "runtime"
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.compact_threshold_tokens = 500
    config.compact_keep_messages = 4
    return config


def test_b1_confidence_threshold_blocks_uncertain_overwrite(tmp_path) -> None:
    config = _config(tmp_path)
    config.confidence_threshold = 0.7
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("person", "first", "Mình đang sống ở Huế.")
    agent.reply("person", "correction", "Có lẽ mình đang sống ở Đà Nẵng.")

    assert "- location: Huế" in agent.profile_store.read_text("person")
    assert "Đà Nẵng" not in agent.profile_store.read_text("person")

    permissive_config = _config(tmp_path / "permissive")
    permissive_config.confidence_threshold = 0.4
    permissive_agent = AdvancedAgent(permissive_config, force_offline=True)
    permissive_agent.reply("person", "uncertain", "Có lẽ mình đang sống ở Đà Nẵng.")
    assert "- location: Đà Nẵng" in permissive_agent.profile_store.read_text("person")


def test_b2_decay_accounts_for_age_and_reinforcement(tmp_path) -> None:
    config = _config(tmp_path)
    config.confidence_threshold = 0.7
    now = [datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()]
    clock = lambda: now[0]
    agent = AdvancedAgent(config, force_offline=True, clock=clock)

    agent.reply("single", "learn", "Mình đang sống ở Huế.")
    for _ in range(4):
        agent.reply("reinforced", "learn", "Mình đang sống ở Huế.")

    now[0] += 90 * 24 * 60 * 60
    single_answer = agent.reply("single", "fresh", "Mình đang sống ở đâu?")["response"].casefold()
    reinforced_answer = agent.reply("reinforced", "fresh", "Mình đang sống ở đâu?")["response"].casefold()

    assert "huế" not in single_answer
    assert "huế" in reinforced_answer


@dataclass
class FakeModelMessage:
    content: str
    usage_metadata: dict[str, int]


class FakeChatModel:
    def __init__(self) -> None:
        self.messages = []

    def invoke(self, messages):
        self.messages = messages
        return FakeModelMessage(
            content="Mình nhớ bạn đang sống ở Huế.",
            usage_metadata={"input_tokens": 25, "output_tokens": 8, "total_tokens": 33},
        )


def test_b3_live_mode_uses_configured_chat_model(monkeypatch, tmp_path) -> None:
    import agent_advanced
    import agent_baseline

    config = _config(tmp_path)
    config.live_mode = True
    fake_model = FakeChatModel()
    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda _model_config: fake_model)
    monkeypatch.setattr(agent_baseline, "build_chat_model", lambda _model_config: fake_model)

    agent = AdvancedAgent(config, force_offline=False)
    result = agent.reply("person", "live-thread", "Mình đang sống ở Huế.")

    assert result["mode"] == "live"
    assert result["response"] == "Mình nhớ bạn đang sống ở Huế."
    assert result["provider_usage"] == {
        "input_tokens": 25,
        "output_tokens": 8,
        "total_tokens": 33,
    }
    assert fake_model.messages[0][0] == "system"
    assert "location: Huế" in fake_model.messages[0][1]
    assert fake_model.messages[-1] == ("user", "Mình đang sống ở Huế.")

    baseline = BaselineAgent(config, force_offline=False)
    baseline_result = baseline.reply("person", "baseline-live", "Xin chào")
    assert baseline_result["mode"] == "live"
    assert baseline.token_usage("baseline-live") > 0
    assert baseline.memory_file_size("person") == 0
