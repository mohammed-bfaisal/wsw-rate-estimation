# Vendored code — do not edit here

Everything in this folder (except this note) is vendored from **wsw-body-to-ned** `dist/core_vendor/`
(bodyned.core 1.0.0). Bundle built from source commit `81d09f41259f92623517ffb791a6e11dbb2c528d`
(recorded in `VENDOR_MANIFEST.json`); copied when wsw-body-to-ned HEAD was `1a02b3f897d8377ecc31c6af261d1f884d41cd7f`.
It is our own team's code (MIT), copied rather than imported so this repo stands alone.

Do not edit these files: fixes go to wsw-body-to-ned first, then the bundle is re-exported and re-copied.
`tests/unit/test_vendor_integrity.py` fails if any file changes.

Why the header is here and not inside each file: the plan (task 10.0) asks for a "vendored from" header in each
file, but editing the files would break the sha256 contract with `VENDOR_MANIFEST.json` and the upstream drift
check. The header lives in this note instead (see docs/PLAN_ADAPTATIONS.md).
