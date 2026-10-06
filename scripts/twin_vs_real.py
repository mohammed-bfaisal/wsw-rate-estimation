"""Twin-versus-real comparison for E10 (PLAN_00 Appendix T6): reads the ``summary.json`` that ``rateest run`` wrote
for a twin run and for a real run and prints ``quantity | twin | real | ratio | verdict``.

    python scripts/twin_vs_real.py <twin_out_dir> <real_out_dir>

A missing directory, file or value prints NOT MEASURED (there is no real data yet). Verdict: "consistent" when the
ratio real/twin is within 0.5-2, "differs" otherwise; the twin is datasheet-level, so a factor of 2 is the honest
resolution of this comparison, not a pass mark.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

QUANTITIES = [
    ("roll angle noise (deg)", lambda s: s["r_deg"][0]),
    ("pitch angle noise (deg)", lambda s: s["r_deg"][1]),
    ("yaw angle noise (deg)", lambda s: s["r_deg"][2]),
    ("backward-difference hover noise (deg/s)", lambda s: s["backward_diff"]["noise_dps"]),
    ("backward-difference lag (ms)", lambda s: s["backward_diff"]["lag_ms"]),
    ("NIS-consistent q (rad^2/s^3)", lambda s: s["nis_consistent"]["q"]),
    ("best-fast q (rad^2/s^3)", lambda s: s["best_fast"]["q"]),
    ("best-fast lag (ms)", lambda s: s["best_fast"]["lag_ms"]),
    ("best-fast hover noise (deg/s)", lambda s: s["best_fast"]["noise_dps"]),
    ("best-slow q (rad^2/s^3)", lambda s: s["best_slow"]["q"]),
    ("best-slow RMSE (deg/s)", lambda s: s["best_slow"]["rmse_dps"]),
    ("best-fast RMSE (deg/s)", lambda s: s["best_fast"]["rmse_dps"]),
]


def _load(d: str) -> dict | None:
    p = Path(d) / "summary.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _get(s: dict | None, fn):
    if s is None:
        return None
    try:
        v = fn(s)
        return float(v) if v is not None else None
    except (KeyError, TypeError, IndexError):
        return None


def table(twin: dict | None, real: dict | None) -> str:
    out = [f"twin: {(twin or {}).get('source', 'NOT MEASURED')}   real: {(real or {}).get('source', 'NOT MEASURED')}",
           "", "| quantity | twin | real | ratio | verdict |", "|---|---|---|---|---|"]
    for name, fn in QUANTITIES:
        a, b = _get(twin, fn), _get(real, fn)
        fa = "NOT MEASURED" if a is None else f"{a:.4g}"
        fb = "NOT MEASURED" if b is None else f"{b:.4g}"
        if a is None or b is None or a == 0:
            ratio, verdict = "NOT MEASURED", "NOT MEASURED"
        else:
            r = b / a
            ratio, verdict = f"{r:.3g}", ("consistent" if 0.5 <= r <= 2.0 else "differs")
        out.append(f"| {name} | {fa} | {fb} | {ratio} | {verdict} |")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    print(table(_load(argv[0]), _load(argv[1])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
