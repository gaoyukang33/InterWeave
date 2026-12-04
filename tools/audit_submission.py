#!/usr/bin/env python3
"""Fail closed when a supplementary-code directory contains private material."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys


TEXT_SUFFIXES = {
    ".cfg", ".csv", ".env", ".example", ".ini", ".json", ".md", ".py",
    ".sh", ".toml", ".tsv", ".txt", ".yaml", ".yml",
}
FORBIDDEN_SUFFIXES = {
    ".7z", ".ckpt", ".joblib", ".log", ".npy", ".npz", ".pkl", ".pt",
    ".pth", ".pyc", ".rar", ".tar", ".tgz", ".zip",
}
FORBIDDEN_PARTS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache"}
PRIVATE_PATTERNS = {
    "private_ipv4": re.compile(r"\b(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)\d{1,3}(?:\.\d{1,3}){2}\b"),
    "private_mount": re.compile(r"/(?:ALG|data\d*|mnt)/(?:[^\s'\"]+/){1,}"),
    "home_path": re.compile(r"/(?:home|Users)/[^/\s'\"]+/"),
    "author_identifier": re.compile(r"(?i)\b(?:yukang|gaoyukang|lenovo)\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{30,}\b"),
    "generic_secret": re.compile(r"(?i)(?:password|passwd|api[_-]?key|secret|token)\s*[:=]\s*['\"][^'\"]{6,}['\"]"),
}
PROVENANCE_TERMS = re.compile(r"(?i)inf[-]?bagel")
ALLOWED_PROVENANCE_FILE = "THIRD_PARTY_NOTICE.md"


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    failures: list[str] = []

    for path in iter_files(root):
        relative = path.relative_to(root)
        if any(part in FORBIDDEN_PARTS for part in relative.parts):
            failures.append(f"forbidden cache/metadata path: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            failures.append(f"forbidden artifact type: {relative}")
        if relative.as_posix() == "tools/audit_submission.py":
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {
            "README", "LICENSE", "NOTICE"
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            failures.append(f"non-text file with text-like suffix: {relative}")
            continue
        for label, pattern in PRIVATE_PATTERNS.items():
            if pattern.search(text):
                failures.append(f"{label}: {relative}")
        if relative.as_posix() != ALLOWED_PROVENANCE_FILE and PROVENANCE_TERMS.search(text):
            failures.append(f"third-party provenance outside notice: {relative}")

    if failures:
        print("Submission audit failed:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print(f"Submission audit passed: {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
