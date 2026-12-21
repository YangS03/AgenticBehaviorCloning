# ars.base.contracts.agent

Plain data contracts shared by agent runs: budgets, policy session settings, log codec, reconstruction exceptions, usage and the choice of the Codex backend. agent_workflows, front.agent_terminal, app.learning and base.project.bundle use them.

| Module | Content | Test |
|---|---|---|
| [budgets.py](budgets.py) + [budgets.json](budgets.json) | Pipeline budgets in `budgets.json` (`ars.budget-limits.v1`): `stages` (recon, video_analysis, seal, episodes, review, assemble), `rollout`, `session`, and overrides per profile in `profiles`. Defaults for one episode are in [episode.json](../episode.json). Token budgets count output tokens only. The `--budget-file` of a run overrides any key, up or down | [test_pipeline](../../../../../tests/unit/test_pipeline.py) |
| [policy.py](policy.py) | Policy session settings `ars.agent-policy.v1`: action space (eef / joint), hard limits per action `CAPS`, `DEFAULTS`, `check(policy)`, `speed_fraction(policy)`. The agent terminal and RL training read the same document, see [agent tiers](../../../../../docs/specs/agent-tiers.md) | [test_rl_contracts](../../../../../tests/unit/test_rl_contracts.py) |
| [codex_backend.py](codex_backend.py) | Whether Codex uses the user's account (default) or an OpenAI-compatible API. The connection is `codex_api` in the environment's `ars-env.json`, or the JSON file named by `ARS_CODEX_API`. `ARS_AGENT_TERMINAL_CODEX_BACKEND` selects the backend of the agent terminal. After the API has failed for `FALLBACK_S` (300 s), Codex switches to the account; with `account_fallback: false` the call is given up instead | [test_codex_backend](../../../../../tests/unit/test_codex_backend.py) |
| [delegation.py](delegation.py) | Role table `ROLES` for delegated work (builder and finisher of multi-worker; the first is the default). The workflow driver and the `role` of `ars_delegate` share it | [test_agent_delegate](../../../../../tests/unit/test_agent_delegate.py) |
| [docs_index.py](docs_index.py) | Index `.docs.json` of the instruction documents a workflow renders (`ARS_AGENT_DOCS_ROOT`), document names, sections by heading, byte limit of one `ars_docs_read` call | [test_agent_docs_read](../../../../../tests/unit/test_agent_docs_read.py) |
| [log_codec.py](log_codec.py) | Lossless delta coding of the session tool log and RPC log. `records(path)` reads it back; a blob that was not packed is marked `not packaged` | [test_agent_session_log](../../../../../tests/unit/test_agent_session_log.py) |
| [recon_log.py](recon_log.py) | Section depth of the reconstruction log log.md and its coverage of build revisions | [test_r2s_final](../../../../../tests/unit/test_r2s_final.py) |
| [run_profile.py](run_profile.py) | Time profile switch `ARS_RUN_PROFILE` (on by default, `0` turns it off) and schema `ars.run-profile.v1`, shared by the pipeline and the editor worker | [test_run_profile](../../../../../tests/unit/test_run_profile.py) |
| [usage.py](usage.py) | `charged_tokens(usage)`: budgets count output tokens only; input, cached_input and output are recorded unchanged | [test_pipeline](../../../../../tests/unit/test_pipeline.py) |

## Interface

```text
# budgets.py
PATH; DEFAULTS; SOURCE; resolve(budget_file=None, profile=None); section(limits, name); where(limits, path); table(limits); summary(limits)
# policy.py
SCHEMA; WAIT_LIMIT; CAPS; DEFAULTS; check(policy); speed_fraction(policy)
# delegation.py
ROLES
# codex_backend.py
ACCOUNT; API; CONNECTION_ENV; FALLBACK_S; check(name); connection(environ=None); provider_args(conn); redact(value); failure(text)
```

Run a test with `python -m unittest tests.unit.<module>`.
