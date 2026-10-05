"""Task 10.10: docs/NASA_PROVENANCE.yaml follows the PLAN_00 schema, and every module with a NASA-INSPIRATION
header is listed in it (and vice versa for our own, non-vendored files)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "NASA_PROVENANCE.yaml"
KEYS = {"id", "experiment", "nasa_source", "licence", "role", "our_files", "summary", "adaptation", "verification",
        "status", "notes"}
ROLES = {"ORACLE", "DESIGN-REFERENCE", "PORTED-IDEA", "COPIED-WITH-NOTICE", "CITED-ONLY"}
STATUS = {"used", "unavailable-locally", "rejected"}


def _entries():
    return yaml.safe_load(DOC.read_text(encoding="utf-8"))


def test_schema_fields_and_values():
    ents = _entries()
    assert len(ents) >= 6
    ids = [e["id"] for e in ents]
    assert len(set(ids)) == len(ids)
    for e in ents:
        assert set(e) == KEYS, e["id"]
        assert re.fullmatch(r"P-rateest-\d\d", e["id"])
        assert e["experiment"] == "E10"
        assert {"repo", "commit", "path", "symbol"} <= set(e["nasa_source"])
        assert e["role"] in ROLES and e["status"] in STATUS, e["id"]
        for f in e["our_files"]:
            assert (ROOT / f).exists(), (e["id"], f)


def test_verification_tests_exist():
    for e in _entries():
        for v in e["verification"]:
            path, _, name = v.partition("::")
            p = ROOT / path
            assert p.exists(), (e["id"], v)
            if name:
                assert re.search(rf"^def {re.escape(name)}\(", p.read_text(encoding="utf-8"), re.M), (e["id"], v)


def test_every_header_is_registered():
    listed = {f for e in _entries() for f in e["our_files"]}
    for p in (ROOT / "src" / "rateest").rglob("*.py"):
        if "_core" in p.parts:
            continue
        if "NASA-INSPIRATION:" in p.read_text(encoding="utf-8"):
            assert p.relative_to(ROOT).as_posix() in listed, p


def test_plan_sources_are_all_accounted_for():
    text = DOC.read_text(encoding="utf-8")
    for needle in ("PrognosticsAlgorithmLibrary", "AD_rateEst", "savgol_cubic_dx", "OnAIR", "SpinnerFSW",
                   "UDTimeUpdate"):
        assert needle in text, needle
