"""Drift check for a vendored copy of wsw-body-to-ned's core (copied from dist/core_vendor/check_vendor.py).

    python check_vendor.py <folder holding VENDOR_MANIFEST.json> [<package folder>]

The package folder defaults to <folder>/core when it exists (upstream bundle), else <folder> itself
(consumer layout, manifest copied into src/<pkg>/_core).

Exit 0 when every file listed in the manifest exists with the recorded sha256 (CRLF normalised to LF) and no
extra .py file is present; exit 1 with a list of differences otherwise. Fixes go to wsw-body-to-ned first; then
re-copy the bundle (never edit the vendored files in place).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

OWN_FILES = {"check_vendor.py", "test_vendor_drift.py"}


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check(manifest_dir, package_dir=None) -> list:
    manifest_dir = Path(manifest_dir)
    man = json.loads((manifest_dir / "VENDOR_MANIFEST.json").read_text(encoding="utf-8"))
    if package_dir:
        pkg = Path(package_dir)
    elif (manifest_dir / man.get("package_dir", "core")).is_dir():
        pkg = manifest_dir / man.get("package_dir", "core")      # the upstream bundle layout
    else:
        pkg = manifest_dir                                          # consumer layout: manifest inside the package
    problems = []
    for rel, info in man["files"].items():
        if not rel.startswith("core/"):
            continue
        p = pkg / rel[len("core/"):]
        if not p.exists():
            problems.append(f"missing: {rel}")
        elif sha256_lf(p) != info["sha256"]:
            problems.append(f"changed: {rel}")
    listed = {rel[len("core/"):] for rel in man["files"] if rel.startswith("core/")}
    for p in sorted(pkg.rglob("*.py")):
        if "__pycache__" in p.parts or (p.parent == pkg and p.name in OWN_FILES):
            continue
        rel = p.relative_to(pkg).as_posix()
        if rel not in listed:
            problems.append(f"extra: core/{rel}")
    return problems


if __name__ == "__main__":
    probs = check(*sys.argv[1:3]) if len(sys.argv) > 1 else check(Path(__file__).parent)
    for p in probs:
        print(p)
    print("vendor OK" if not probs else f"vendor DRIFT: {len(probs)} problem(s)")
    sys.exit(1 if probs else 0)
