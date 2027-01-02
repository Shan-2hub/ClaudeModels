"""Fail CI if tracked project files contain recognizable API credentials."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS = (
    re.compile(rb"sk-ant-api\d{2}-[A-Za-z0-9_-]{20,}"),
    re.compile(rb"sk-proj-[A-Za-z0-9_-]{20,}"),
    re.compile(rb"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9]{32,}"),
)


def main() -> int:
    tracked = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "-z"],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout.split(b"\0")
    findings = []
    for encoded_path in tracked:
        if not encoded_path:
            continue
        path = Path(encoded_path.decode("utf-8", errors="strict"))
        if path.name == ".env" or not path.is_file():
            continue
        content = path.read_bytes()
        if any(pattern.search(content) for pattern in PATTERNS):
            findings.append(path.as_posix())
    if findings:
        print("Credential-like token found in tracked file(s):")
        for name in findings:
            print(name)
        return 1
    if ".env" in {path.decode("utf-8", errors="strict") for path in tracked if path}:
        print(".env must not be tracked.", file=sys.stderr)
        return 1
    print("Secret scan passed: no credential patterns or tracked .env file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
