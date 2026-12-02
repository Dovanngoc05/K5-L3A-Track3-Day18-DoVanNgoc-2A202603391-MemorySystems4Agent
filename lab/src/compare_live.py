from __future__ import annotations

import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from config import load_config


_DEMO_MESSAGE = (
    "Mình đang sống ở Huế. Mình thích câu trả lời ngắn gọn. "
    "Hãy giải thích ngắn gọn persistent memory là gì."
)


def _run_mode(config, force_offline: bool) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="day18-live-compare-") as temp_dir:
        run_config = replace(config, state_dir=Path(temp_dir))
        run_config.state_dir.mkdir(parents=True, exist_ok=True)
        agent = AdvancedAgent(run_config, force_offline=force_offline)
        started = time.perf_counter()
        result = agent.reply("bonus-demo-user", "demo-thread", _DEMO_MESSAGE)
        elapsed = time.perf_counter() - started

        response = str(result["response"])
        secret = run_config.model.api_key
        if secret:
            response = response.replace(secret, "[REDACTED]")

        return {
            "mode": result["mode"],
            "response": response,
            "estimated_agent_tokens": agent.token_usage("demo-thread"),
            "estimated_prompt_tokens": agent.prompt_token_usage("demo-thread"),
            "provider_usage": result.get("provider_usage"),
            "elapsed_seconds": round(elapsed, 3),
        }


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    if not config.live_mode:
        raise RuntimeError(
            "Live mode is not configured. Set LLM_PROVIDER and the provider credentials "
            "in your local environment or ignored .env file; never commit secrets."
        )

    offline_result = _run_mode(config, force_offline=True)
    live_result = _run_mode(config, force_offline=False)
    print(json.dumps(
        {
            "provider": config.model.provider,
            "model": config.model.model_name,
            "offline": offline_result,
            "live": live_result,
            "note": "The demo prompt is fixed and contains no personal data. Do not share API keys.",
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
