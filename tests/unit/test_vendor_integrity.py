"""Task 10.0: the vendored core (src/rateest/_core) matches its VENDOR_MANIFEST.json, and, when the sibling
wsw-body-to-ned checkout exists, the manifest still matches the upstream bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CORE = REPO / "src" / "rateest" / "_core"
UPSTREAM = REPO.parent / "wsw-body-to-ned" / "dist" / "core_vendor"


def _sha_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _manifest(folder: Path) -> dict:
    return json.loads((folder / "VENDOR_MANIFEST.json").read_text(encoding="utf-8"))


def test_every_vendored_file_matches_manifest():
    man = _manifest(CORE)
    core_files = {rel: info for rel, info in man["files"].items() if rel.startswith("core/")}
    assert len(core_files) >= 10
    bad = [rel for rel, info in core_files.items() if _sha_lf(CORE / rel[len("core/"):]) != info["sha256"]]
    assert not bad, f"vendored files changed (fix upstream in wsw-body-to-ned, then re-vendor): {bad}"


def test_no_extra_python_files_in_vendor():
    man = _manifest(CORE)
    listed = {rel[len("core/"):] for rel in man["files"] if rel.startswith("core/")}
    extra = [p.relative_to(CORE).as_posix() for p in CORE.rglob("*.py")
             if "__pycache__" not in p.parts and p.relative_to(CORE).as_posix() not in listed
             and p.name != "check_vendor.py"]
    assert not extra, extra


def test_check_vendor_script_agrees():
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_vendor", CORE / "check_vendor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.check(CORE, CORE) == []


def test_vendored_from_note_names_source_commit():
    note = (CORE / "VENDORED_FROM.md").read_text(encoding="utf-8")
    assert _manifest(CORE)["source_commit"] in note
    assert "do not edit" in note.lower()


def test_manifest_matches_upstream_bundle():
    if not (UPSTREAM / "VENDOR_MANIFEST.json").exists():
        pytest.skip("wsw-body-to-ned not present next to this repo; upstream drift not checked")
    ours, theirs = _manifest(CORE), _manifest(UPSTREAM)
    assert ours["core_tree_sha256"] == theirs["core_tree_sha256"], (
        "upstream core changed: re-vendor from wsw-body-to-ned/dist/core_vendor")
    assert ours["files"] == theirs["files"]


def test_vendored_core_imports_standalone():
    from rateest._core import CORE_VERSION, quat

    assert CORE_VERSION == _manifest(CORE)["core_version"]
    assert quat.multiply(quat.IDENTITY, quat.IDENTITY).tolist() == [1.0, 0.0, 0.0, 0.0]
