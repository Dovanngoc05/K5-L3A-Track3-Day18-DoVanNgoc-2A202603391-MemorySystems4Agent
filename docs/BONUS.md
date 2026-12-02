# Bonus implementations — Day18 Track3

The required lab remains offline by default. These optional features are independent
of the core score and are covered by `lab/tests/student/test_bonus_features.py`.

## B1 — Confidence threshold

`extract_profile_updates_with_confidence` assigns confidence `0.95` to explicit
statements and `0.45` to hedged/future-oriented statements. `AdvancedAgent` only
upserts facts at or above `LabConfig.confidence_threshold`; an uncertain update
therefore cannot overwrite a more trusted stored fact. The threshold is configured
with `PROFILE_CONFIDENCE_THRESHOLD` or directly on `LabConfig` in tests.

This is a deterministic linguistic heuristic, not a calibrated probability. Add
phrasing patterns only with tests for both false acceptance and false rejection.

## B2 — Age decay with reinforcement

Advanced stores confidence, update time, and confirmation count in `MemoryMeta.json`
beside each user's `User.md`. Effective confidence is:

```text
confidence * 0.5 ** (
    age_days / (90 * (1 + log2(confirmations)))
)
```

The default 90-day half-life is intentionally a small, explainable policy. Each
reconfirmation refreshes age and increases the reinforcement count. Facts below the
configured confidence threshold are omitted from recall and the prompt, but are not
deleted from disk. `AdvancedAgent` accepts an optional clock callable for deterministic
age tests; normal use defaults to the system clock. `memory_file_size` includes both
the profile and its metadata sidecar.

## B3 — Live model

When `LabConfig.live_mode` is true and `force_offline=False`, Baseline and Advanced
construct the configured provider via `build_chat_model`. Baseline sends only
thread messages; Advanced sends profile, summary, and thread messages. Both agents
keep their separate memory contracts. `force_offline=True` always selects local
deterministic behavior and does not initialize a provider. Provider errors are
surfaced to the caller; there is no silent fallback to offline. When returned by
the provider, usage metadata is included as `provider_usage` in the reply.

Install optional packages from the repository root:

```powershell
python -m pip install -r lab/config/requirements-live.txt
```

Configure `LLM_PROVIDER`, `LLM_MODEL`, and the matching credential in a local
environment or ignored `.env`. Never commit `.env`, keys, or logs containing secrets.
Run a small comparison with a fixed, non-personal prompt:

```powershell
python lab/src/compare_live.py
```

The script prints offline and live responses, estimated counters, provider usage
when available, and elapsed time. It does not print credentials. Live tests use a
fake model and never make network calls; a real provider run is a separate manual
verification and may incur cost.
