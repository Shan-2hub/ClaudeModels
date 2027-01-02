from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_docker_and_ci_configuration_exclude_secrets():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "ANTHROPIC_API_KEY=" not in dockerfile
    assert "mkdir -p /app/traces /app/evidence" in dockerfile
    assert "chown -R appuser:appuser /app" in dockerfile
    assert ".env" in dockerignore
    assert "env_file:" in compose
    assert "pytest --cov" in workflow
    assert "ruff check" in workflow
    assert "check_secrets.py" in workflow


def test_all_task_jsonl_fixtures_are_structured_and_labeled():
    trace_names = [
        "task1_sdk_setup.jsonl",
        "task2_tool_use.jsonl",
        "task3_stop_reasons.jsonl",
        "task4_long_context.jsonl",
        "task5_cross_vendor.jsonl",
    ]
    for name in trace_names:
        path = ROOT / "traces" / name
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert records
        assert all(
            record["execution_mode"] in {"mocked_test", "live_api", "manual_verification"}
            for record in records
        )
        assert all(record.get("request_id") for record in records)
        assert all(record.get("correlation_id") for record in records)


def test_local_docker_smoke_evidence_is_honestly_labeled():
    record = json.loads((ROOT / "evidence" / "deployment_checks" / "docker-smoke.json").read_text())
    assert record["execution_mode"] == "manual_verification"
    assert record["health_http_status"] == 200
    assert record["readiness_http_status"] == 503
    assert record["provider_credentials_supplied"] is False
    assert record["provider_api_calls_made"] is False
