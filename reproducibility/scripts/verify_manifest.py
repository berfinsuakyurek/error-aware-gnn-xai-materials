#!/usr/bin/env python3
"""Verify SHA-256 entries in a publication manifest without modifying artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path, help="CSV with path and sha256 columns")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    failures: list[str] = []
    checked = 0
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"path", "sha256"}.issubset(reader.fieldnames):
            raise ValueError("Manifest must contain path and sha256 columns")
        for row in reader:
            target = (args.root / row["path"]).resolve()
            if not target.is_file():
                failures.append(f"MISSING: {row['path']}")
                continue
            actual = sha256_file(target)
            checked += 1
            if actual.lower() != row["sha256"].strip().lower():
                failures.append(f"HASH MISMATCH: {row['path']}")

    print(f"Checked files: {checked}")
    if failures:
        print("\n".join(failures))
        raise SystemExit(1)
    print("Manifest verification: PASS")


if __name__ == "__main__":
    main()
