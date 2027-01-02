# ClaudeModels — Topic 14 Assessment

Incremental implementation of the five Topic 14 tasks: Anthropic Messages API
setup, allowlisted tool use, stop-reason handling, measured long-context runs,
and a ten-prompt Claude/OpenAI comparison. A separate FastAPI adapter exposes
the tasks without changing the command-line entry points.

**Live evidence status:** checked-in traces and ordinary tests are explicitly
mocked/offline. No Anthropic live request or 100k-token run is claimed. Add
`ANTHROPIC_API_KEY` to local `.env` before running Claude tasks; configure
`OPENAI_API_KEY` as well for a live vendor comparison. Live calls incur provider
charges.

## Architecture

```mermaid
flowchart TD
  CLI[Task CLI scripts] --> Common[Shared Claude client]
  API[FastAPI routes] --> Services[Task service adapters]
  Services --> CLI
  Common --> Anthropic[Anthropic Messages API]
  Eval[Cross-vendor evaluator] --> Anthropic
  Eval --> OpenAI[OpenAI Chat Completions API]
  Common --> Trace[Redacted JSONL traces]
  Eval --> Reports[JSON / Markdown / CSV reports]
  Tests[Offline pytest suite] --> Fakes[SDK-shaped fake clients]
```

## Technology

- Python 3.10+
- Anthropic and OpenAI Python SDKs
- FastAPI, Pydantic, Uvicorn
- pytest, pytest-cov, coverage.py, Ruff
- JSON Schema validation for tool inputs
- Docker and GitHub Actions

## Repository structure

```text
app/                     FastAPI schemas, routes, and service adapters
docs/IMPLEMENTATION_AUDIT.md  Pre-change repository audit
evidence/                Mock/live distinction, generated reports, test outputs
scripts/check_secrets.py Tracked-file credential pattern check
tests/                   Offline unit/API/deployment tests
traces/                  Redacted structured JSONL trace examples
claude_common.py         Shared API safeguards, budgets, retries, traces
task1_sdk_setup.py       Task 1
task2_tool_use.py        Task 2
task3_stop_reasons.py    Task 3
task4_long_context.py    Task 4
task5_cross_vendor.py    Task 5
```

The pre-upgrade audit records that `index.html` was not present at that time.
A static project overview was added to the repository afterward.

## Setup and secrets

Create a virtual environment and install exact versions from the lock-style
requirements file:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set credentials in `.env` in the project root. `.env` is ignored by Git and
excluded from Docker build context. `.env.example` documents required names.
Scripts load `.env` with python-dotenv; production deployments should supply
environment variables through the deployment platform's secret manager.

Optional rate overrides (USD per million tokens) are
`CLAUDE_INPUT_USD_PER_MILLION`, `CLAUDE_OUTPUT_USD_PER_MILLION`,
`OPENAI_INPUT_USD_PER_MILLION`, and `OPENAI_OUTPUT_USD_PER_MILLION`. Defaults
are estimates for Claude Sonnet 5.6 and GPT-4.1 mini, based on the providers'
published standard rates checked during this update ([Anthropic](https://platform.claude.com/docs/en/about-claude/pricing),
[OpenAI](https://developers.openai.com/api/docs/pricing)); verify current
pricing before use.
Cost reports are estimates from provider-reported token usage and never confirm
provider billing.

## Run each assessment task

```powershell
python task1_sdk_setup.py
python task2_tool_use.py
python task3_stop_reasons.py
python task4_long_context.py --tokens 10000
python task4_long_context.py --tokens 50000
python task4_long_context.py --tokens 100000
python task5_cross_vendor.py
```

Task 1 and Task 3 prompt interactively. Task 2 demonstrates a bounded
`word_count` tool; it cannot execute arbitrary local code. Task 4 uses the
Anthropic count-token endpoint to tune its synthetic document, measures the
full request and writes JSON/Markdown under
`evidence/benchmark_reports/`. It records token-count, inference, and
end-to-end latency, actual usage, retries, and estimated cost. `--timeout`
sets the per-request timeout. A 100k-token run is opt-in and potentially
expensive.

Task 5 sends the same ten fixed prompts to each vendor. It writes
`evidence/cross_vendor_results.json`,
`evidence/cross_vendor_results.md`, and
`evidence/cross_vendor_summary.csv`. Objective fields include provider/model,
API status, token usage, latency, retries, estimated cost, and error rates.
Instruction-following and completeness are explicitly labeled heuristics;
they are not semantic-quality scores. Prompt 7 has a deterministic JSON
validity check. Human review remains necessary.

## Tests, coverage, lint, and secret check

All normal tests use fake clients and require no API keys or paid requests:

```powershell
python -m pytest -q
python -m pytest --cov --cov-report=term-missing --cov-report=xml
python -m ruff check .
python -m ruff format --check .
python scripts/check_secrets.py
```

Coverage is configured with a 65% minimum. The tests exercise request shapes,
auth/configuration failure, timeouts, rate-limit retry and exhaustion,
validation and budgets, traces/redaction, tool flow, all stop reasons,
long-context reports and context errors, comparison reports, API status/input
limits, and deployment configuration. Live SDK/network interactions, real
provider pricing, and a public deployment are integration tasks; they are not
simulated by this test suite. The separately recorded local Docker build and
smoke test do not exercise live model APIs.

Latest offline run: **49 passed**, **88% total coverage** (65% minimum). Full
terminal and coverage output is saved in
[`evidence/test_results/pytest-coverage.txt`](./evidence/test_results/pytest-coverage.txt).

## FastAPI backend

Start locally:

```powershell
uvicorn app.main:app --reload
```

Endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness |
| GET | `/ready` | Reports whether both provider keys are configured; does not return key values |
| POST | `/tasks/sdk-setup` | Prompt-based Claude request |
| POST | `/tasks/tool-use` | Bounded tool loop |
| POST | `/tasks/stop-reasons` | Explicit stop-reason task |
| POST | `/tasks/long-context` | 10k/50k/100k-token benchmark |
| POST | `/tasks/cross-vendor` | Same ten prompts against both vendors |

OpenAPI docs are available at `/docs`. POST bodies are Pydantic-validated,
prompt length and request body size are limited, timeout and token budgets are
capped, and request IDs propagate through the `X-Correlation-ID` header and
traces. Blocking SDK tasks are ordinary `def` routes, which FastAPI dispatches
to its worker threadpool. Errors return safe structured JSON; authorization
data and provider error bodies are not returned.

## Docker

Ensure local `.env` exists, then:

```powershell
docker compose up --build
```

The image runs as a non-root user and contains no credentials; Compose passes
`.env` at runtime. Do not bake secrets into build arguments or image layers.
Use the platform's secret manager outside local development. `/health` is the
container health check. A local Docker image build and container smoke test
were performed with empty provider credentials: UID 10001, writable evidence
directories, `/health` 200, and `/ready` 503. The record is
`evidence/deployment_checks/docker-smoke.json`. Compose startup and public
deployment have not been verified.

## CI and trace/evidence policy

`.github/workflows/ci.yml` runs the pinned dependencies, offline pytest with
coverage, Ruff lint/format checks, and a tracked-file secret-pattern scan on
Python 3.10–3.12. It does not use provider secrets or call paid APIs.

Each `traces/task*.jsonl` example has an `execution_mode` field and is marked
`mocked_test`. Runtime traces record request/correlation IDs, provider/model,
timing, token counts, retries, stop reasons, and outcomes; prompts, tool
results, keys, and authorization headers are not written. `evidence/live_runs/`
is intentionally empty until actual provider calls succeed. Never relabel a
mocked fixture as live evidence.

## Demo and submission checklist

Record a Loom/YouTube walkthrough after API keys are configured. Demonstrate
Tasks 1–5, the test/coverage commands, the API health/readiness and task routes,
the tool-result turn, and real generated measurement/comparison reports.
Clearly state if a segment is mocked; avoid displaying `.env` or credentials.
Push the resulting video/repository links through the LMS. This project does
not claim to have uploaded a demo video or performed the LMS submission.

## Reflection

The existing five task scripts were retained and strengthened in place. Shared
Claude handling now separates SDK calls from response acceptance, uses the
top-level system parameter, configures timeouts per call, retries only typed
transient errors, enforces request budgets, and records redacted structured
traces. A correlation identifier follows requests through the API adapter and
provider headers. Tool inputs are validated against a closed JSON schema and
an allowlist, and the SDK's original assistant content blocks and tool IDs are
preserved in the follow-up turn. No arbitrary code execution is exposed.

Long-context evaluation measures the generated document and complete prompt
with Anthropic's count-token endpoint; separate timing covers token counting,
inference, and total execution. Supported targets are 10k, 50k, and 100k. The
report uses provider token usage and configurable model rates, but pricing
remains an estimate, not a billing statement. Cross-vendor evaluation uses the
same ten prompts and a common transparent rubric. Token usage, latency, retry
counts, estimated cost, errors, structured JSON validity, and response
completion are reported separately. Instruction checks are explicitly
heuristic, not a substitute for human quality review.

Offline tests cover success and failure behavior without API keys or cost.
They cannot verify provider account access, model availability, real latency,
context acceptance, or actual prices. The checked-in JSONL traces are labeled
mocked; there is no live Anthropic evidence because no Anthropic key has been
provided. CI checks tests, coverage, formatting, lint, and credential patterns.
FastAPI supplies bounded, validated endpoints and sanitized errors; Docker and
CI definitions are included, but no deployment is claimed as production
verified. Remaining work is a real 10k/50k/100k run, a real ten-prompt
comparison, a Docker startup check, and a recorded demo after credentials are
configured. Those steps may incur API charges and should be performed by the
repository owner. The audit document records pre-change behavior and explains
which findings were already implemented so the upgrade does not overstate its
scope or claim missing features that were present. Review the hosted CI report
before submission.
