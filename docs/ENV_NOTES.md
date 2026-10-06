# ENV_NOTES — wsw-rate-estimation (Appendix R0)

Detected 2026-10-05 by the PLAN_10 worker.

- OS / shell: Windows 11 Pro 10.0.26200; PowerShell 5.1 primary, Git Bash available.
- Python: global `python` = 3.12.10 (python). No repo venv was
  needed: numpy 2.5.2, scipy 1.18.1, matplotlib 3.11.2, PyYAML, pytest 9.1.1, hypothesis 6.168.3, ruff 0.16.9,
  mypy 2.3.1 are all present globally. Nothing was installed. (`.venv-nasaplan/` is excluded via
  `.git/info/exclude` in case a later worker needs one.)
- Environment variables used for every run: `PYTHONUTF8=1`, `PYTHONDONTWRITEBYTECODE=1`,
  `PYTHONPATH=../wsw-satsim/src` (satsim optional).
- Tools: git yes; gcc yes (msys64 ucrt64); ffmpeg yes; octave MISSING (not needed: PAL KalmanFilter.m is read as a
  spec and ported); pandoc MISSING (report written as Markdown + PNG figures).
- Network: reachable (5 s probe to pypi.org) but not used; the repo works offline.
- satsim: importable from ROOT\wsw-satsim\src (branch nasa-plan-16-satsim, 33b1c46 at start); the shared twin
  answers (`twin_ctl.py status`). This repo uses a PRIVATE in-process twin for experiments (the shared twin is a
  free-falling LEO CubeSat) and only reads the shared one.
- `reports/` and `.venv-nasaplan/` are in `.git/info/exclude`.
