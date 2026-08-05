"""Fail if the commit directory contains data, artifacts, secrets, or stale seeds."""
from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {
    ".csv", ".parquet", ".feather", ".npy", ".npz", ".pt", ".pth", ".pkl",
    ".pickle", ".joblib", ".h5", ".hdf5", ".jsonl", ".log", ".pem", ".key",
    ".p12", ".pfx",
}
FORBIDDEN_PARTS = {"artifacts", "data", "results", "checkpoints", "__pycache__"}
FORBIDDEN_NAMES = {
    ".env", "credentials", "credentials.json", "aws_credentials",
    "aws_config", "cost_ledger.json",
}
TEXT_PATTERNS = {
    "absolute Windows path": re.compile(r"[A-Za-z]:\\\\"),
    "absolute private Unix path": re.compile(r"/(?:home|Users)/"),
    "stale seed-42 checkpoint": re.compile(r"seed[_-]?42|seed42", re.I),
    "embedded S3 URI": re.compile(r"s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", re.I),
    "embedded Braket bucket": re.compile(
        r"amazon-braket-(?!sdk\b|pennylane\b)[a-z0-9][a-z0-9-]{2,}", re.I
    ),
    "AWS access-key identifier": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "GitHub token": re.compile(
        r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|"
        r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"
    ),
    "GitHub token assignment": re.compile(
        r"(?:GITHUB_TOKEN|GH_TOKEN|github[_-]?token|"
        r"personal[_-]?access[_-]?token)\s*(?:=|:)",
        re.I,
    ),
    "AWS account identifier": re.compile(r"\b\d{12}\b"),
    "AWS IAM ARN": re.compile(r"arn:aws:iam::"),
    "Braket task ARN": re.compile(r"arn:aws:braket:[^:\s]+:\d+:quantum-task/"),
    "credential assignment": re.compile(
        r"(?:aws_access_key_id|aws_secret_access_key|aws_session_token|"
        r"secret_access_key|session_token)\s*(?:=|:)", re.I
    ),
    "private-key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}


def main() -> None:
    failures = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        relative = path.relative_to(ROOT)
        if path.name.lower() in FORBIDDEN_NAMES:
            failures.append(f"{relative}: forbidden credential/config filename")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            failures.append(f"{relative}: forbidden artifact extension")
        if any(part.lower() in FORBIDDEN_PARTS for part in relative.parts):
            failures.append(f"{relative}: forbidden artifact directory")
        if path.suffix.lower() in {
            ".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".ini", ".cfg"
        }:
            if relative == Path("scripts/audit_source_tree.py"):
                continue
            text = path.read_text(encoding="utf-8")
            for name, pattern in TEXT_PATTERNS.items():
                if pattern.search(text):
                    failures.append(f"{relative}: {name}")
    if failures:
        raise SystemExit("Source-tree audit failed:\n- " + "\n- ".join(failures))
    print("Source-tree audit passed: no data, checkpoints, local paths, or secrets.")


if __name__ == "__main__":
    main()

