# Implementation Audit

Audit scope: the repository at commit `b398401` before this upgrade. Files named
in the assessment request were inspected. `index.html` was specifically checked
for and is not present in the repository. The local `.env` was checked only for
whether values are empty; secret values were not read into this report.

## Existing implementation

- `claude_common.py` creates Anthropic Messages API requests with a top-level
  `system` argument; it estimates prompt size, supports a token-count endpoint,
  uses a configured SDK timeout, retries selected transient error class names,
  and writes basic JSONL request traces.
- `task1_sdk_setup.py` provides a prompt-based Claude request.
- `task2_tool_use.py` implements a local `word_count` tool, handles Claude
  `tool_use` blocks, and sends `tool_result` blocks on the following turn.
- `task3_stop_reasons.py` shares explicit handling for `end_turn`,
  `max_tokens`, and `tool_use`.
- `task4_long_context.py` builds a repeated synthetic document, measures it
  with Anthropic's count-token endpoint, checks the full request budget, and
  estimates cost and inference/end-to-end latency for a 100k-token run.
- `task5_cross_vendor.py` sends ten shared prompts to Claude and OpenAI and
  creates a Markdown/JSON comparison. OpenAI requests have bounded retry logic.
- `tests/test_assessment.py` contains nine offline tests using SDK-shaped fakes.
- `requirements.txt` pins Anthropic, OpenAI, dotenv, and pytest versions.
- `README.md` documents the scripts, tests, secret handling, and a reflection.
- Four files in `traces/` are static JSON examples, labeled as mocked evidence.
- `.env.example` contains empty credential fields. `.gitignore` excludes
  `.env`, virtual environments, and Python caches.
- `index.html`, a FastAPI backend, Docker configuration, CI, coverage
  configuration, and live execution results are absent.

## Gaps and reliability issues

- Trace events lack request/correlation IDs, execution-mode labels, and a
  consistent outcome schema. Tool traces include raw tool results. Errors are
  traced by exception type but do not consistently identify permanent versus
  transient failures or retries for every provider.
- The Claude timeout is set only when the SDK client is constructed, not
  configurable per request. Retry policy recognizes Anthropic errors by class
  name rather than typed exceptions.
- The token estimate based on serialized character count is only an estimate;
  callers need an explicit measured-token path and must not confuse estimates
  with provider token counts.
- Tool names are allowlisted, but tool arguments are not checked against the
  declared schema before invocation. Malformed/missing IDs, unexpected fields,
  and excessive tool blocks are not explicitly bounded.
- Task 4 uses fixed size/rates, reports only one default evaluation size, and
  does not persist a full JSON/Markdown benchmark report or time token counting
  separately. It can fail on context-window errors without a task-specific
  classification.
- Task 5 records only Claude/OpenAI answers, token counts, and OpenAI latency.
  It does not collect comparable per-provider cost, latency, failures, retry
  counts, structured-output validity, or transparent instruction/completeness
  assessments. Word-count difference is not an evaluation metric.
- Nine tests cover primary flows, but not authentication, permanent errors,
  rate limits, retry exhaustion, malformed response shapes, all input
  validation, trace redaction, API behavior, or deployment checks. There is no
  coverage gate, formatter/linter, or secret-scan CI job.
- Existing evidence fixtures are JSON rather than the requested per-task JSONL
  traces. They are synthetic and must not be represented as live API output.
- Existing documentation does not provide an architecture diagram, backend or
  Docker instructions, or an explicit integration-test boundary.

## Assessment requirement mapping

| Assessment capability | Existing files | Before-upgrade status |
|---|---|---|
| SDK setup / top-level system prompt | `claude_common.py`, `task1_sdk_setup.py` | Implemented; missing correlation IDs and request-level timeout control |
| Tool use and tool results | `task2_tool_use.py` | Basic loop implemented; schema and call-bound validation incomplete |
| Stop reasons | `claude_common.py`, `task3_stop_reasons.py` | Main reasons handled; malformed responses need stronger validation |
| Long context / measurement | `task4_long_context.py` | 100k measurement path exists; sizes, reports, count latency, rates, and error handling incomplete |
| Cross-vendor comparison | `task5_cross_vendor.py` | Ten prompts and basic answers exist; comparable evaluation/metrics incomplete |
| Tests / execution evidence | `tests/`, `traces/` | Offline tests and clearly mocked examples exist; broader failure coverage and JSONL format missing |
| Backend / deployment | None | Missing |
| Documentation / demo readiness | `README.md` | Basic script instructions exist; architecture/backend/Docker/CI guidance missing |

## Proposed incremental changes

1. Add an audit-safe implementation record, then strengthen the existing shared
   clients rather than replacing the task scripts.
2. Add per-request timeouts, typed retry classification, trace correlation and
   outcome metadata, token-budget checks, and strict output validation without
   logging prompts, credentials, or tool-result text.
3. Validate tool inputs against the allowlisted JSON schemas and bound tool
   calls/hops. Preserve SDK content blocks and tool-use IDs.
4. Expand long-context evaluation to 10k/50k/100k with separate count,
   inference, and end-to-end timing; configurable rates; labeled estimates;
   JSON/Markdown reports; and context-limit failure handling.
5. Use one shared, explicitly labeled heuristic rubric for both vendors;
   capture per-provider usage, timing, estimated costs, retries, errors,
   structured validity, and response completeness.
6. Split offline tests by capability and cover errors, traces, secret redaction,
   and API endpoints. Add coverage, formatting/lint, and secret-scan CI checks.
7. Add a separate synchronous FastAPI adapter (so blocking SDK calls run in
   FastAPI's worker threadpool), validated request/response models, health and
   task routes, correlation IDs, safe errors, size/operation bounds, Docker,
   and API tests.
8. Add explicitly labeled mocked JSONL examples and document reproducible
   commands. Live API evidence remains absent unless a real request succeeds;
   ordinary tests must not require paid API access.

The live Anthropic path cannot be demonstrated until an Anthropic key is
provided. No live result is inferred from tests or static fixtures.
