# Topic 14 — Implement Claude Models in Code

Five small Python scripts implement the assessment tasks. Shared Claude API
handling in `claude_common.py` provides timeouts, bounded exponential retries,
input-token budget checks, output validation, stop-reason handling, and JSONL
traces. The cross-vendor task compares the same ten prompts on Claude and
OpenAI. No API keys are committed: `.env` is ignored by Git and `.env.example`
shows the required variable names.

## Setup

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Edit `.env` and set `ANTHROPIC_API_KEY`; also set `OPENAI_API_KEY` for Task 5.
`python-dotenv` loads these variables when scripts start.

## Run tasks

```powershell
python task1_sdk_setup.py
python task2_tool_use.py
python task3_stop_reasons.py
python task4_long_context.py
python task5_cross_vendor.py
python -m pytest -q
```

Task 4 sends a synthetic document measured to at least 100,000 input tokens;
it incurs API charges. Its report includes measured token usage, inference and
end-to-end latency, and estimated cost. The default rates are $3/M input and
$15/M output tokens, an estimate for the configured Claude Sonnet 4 model;
verify current provider pricing before relying on the cost figure. Task 5
makes 20 model calls and writes `evidence/cross_vendor_results.json` and
`evidence/cross_vendor_results.md`. Each script writes structured JSONL to
`traces/` when run. Never publish trace files containing prompts or personal
data; this implementation records metadata rather than request content.

## Tests and evidence

Automated tests run without network access or API keys and verify top-level
system prompts, tool-result turn structure, all three stop reasons, long
context measurements and budget refusal, the ten-prompt comparison, timeout
and retry traces, and output quarantine. The JSON files in `traces/` are
explicitly labeled `mocked_test`; they demonstrate trace shapes, not live
provider calls. Run the commands above with keys set to produce live traces
and real latency/cost figures.

Verified test output:

```text
.........                                                                [100%]
9 passed in 2.70s
```

Secret-pattern check (run from this project folder):

```powershell
Get-ChildItem -Recurse -File | Where-Object { $_.FullName -notmatch '\\.env$|README\\.md$' } |
  Select-String -Pattern 'sk-ant-|sk-proj-' -List
```

Expected output: no matches.

## Reflection

The implementation keeps the provider-specific message format visible rather
than hiding it behind a large abstraction. Claude receives its system prompt
through the top-level `system` argument. Tool requests are treated as structured
blocks, validated against the local allowlist, executed, and returned as
`tool_result` blocks with the original tool-use identifier. The agent only
returns non-empty text after `end_turn`; incomplete, unexpected, or malformed
responses are rejected instead of being presented as successful answers.

Reliability is centralized for the Claude scripts: calls have a configured
timeout, transient failures get at most two exponential-backoff retries, the
agent loop has a hard hop limit, and requests exceeding the local token budget
are refused. Input sizes for ordinary prompts use a conservative character
estimate; Task 4 uses Anthropic's token-count endpoint to measure its generated
document and full request. Traces record outcomes, timing, usage, retries, and
tool results without recording prompts or credentials.

The offline tests verify API call shapes and failure paths using SDK-shaped
fakes, so they run quickly without paid calls. They cannot prove that keys,
account permissions, model availability, or a real 100k-token request work;
those need live execution. Cost is estimated from configured per-token rates
and actual provider usage, not guaranteed billing. Cross-vendor answers can
vary between runs, so only the saved live results provide an empirical
comparison; word-count difference is a simple measurement, not a quality
score. The next improvements would be to store a dated live comparison, verify
pricing against the current provider price sheets, and add an explicit schema
for machine-checking the two vendors' answers. A short demo recording and
public GitHub push must be completed separately after credentials are added.
One implementation challenge was keeping token counting and completion
measurement separate: the count endpoint helps select a genuinely long input,
while response usage is the billing source for the completion. The tool loop
also preserves the SDK's assistant blocks rather than flattening them, because
the following tool-result turn must retain the matching call ID. These
decisions make the behavior inspectable in tests and traces without pretending
that mocked tests are live API evidence.
