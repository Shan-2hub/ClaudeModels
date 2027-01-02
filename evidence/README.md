# Evidence

All checked-in traces are explicitly marked `mocked_test`; none is a live
provider result. Add live run output only after the corresponding real API call
succeeds. Never place API keys, authorization data, or private prompts here.

- `test_results/` contains locally generated offline test and coverage reports.
- `live_runs/` is intentionally empty until real API calls are available.
- `benchmark_reports/` receives actual Task 4 JSON and Markdown reports.
- `deployment_checks/` is reserved for locally verified Docker/API checks.
- Cross-vendor runs write JSON, Markdown, and CSV reports in this directory.

The live Anthropic path remains unavailable until a valid Anthropic API key is
provided. Routine tests use mocks and do not incur provider charges.
