"""Command line: ``rateest`` (see README for the full list).

    rateest tradeoff [--seed N] [--noise-scale K] [--out DIR]     task 10.5: lag-vs-noise sweep on SIMULATED data
    rateest sanity [--q Q] [--out DIR]                               task 10.6: synthetic checks vs steady-state theory
    rateest context [--out DIR]                                      task 10.8: noise amplification 1/dt vs a gyro
    rateest run --source {synthetic,satsim,csv:<path>} [--out DIR]   task 10.9: end-to-end run and 2-page report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__

NL = "\n"


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline=NL)


def _write_tradeoff(res, out: Path, stem: str) -> dict[str, Path]:
    from .e10 import tradeoff as TR

    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / f"{stem}.json", "md": out / f"{stem}.md", "png": out / f"{stem}.png"}
    _write(paths["json"], json.dumps(TR.to_json(res), indent=1, default=float))
    _write(paths["md"], f"# E10 lag-versus-noise trade-off ({res.source})\n\n{res.headline}\n\n"
                        f"{TR.table_markdown(res)}\n")
    TR.plot(res, paths["png"])
    return paths


def cmd_tradeoff(args: argparse.Namespace) -> int:
    import numpy as np

    from .e10 import tradeoff as TR
    from .e10.synthetic import e10_dataset

    log, truth = e10_dataset(seed=args.seed, noise_scale=args.noise_scale)
    res = TR.sweep_log(log, truth["w_body_dps"], np.asarray(log.segment, dtype=object))
    paths = _write_tradeoff(res, Path(args.out), args.stem)
    print(res.headline)
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


def md_table(rows: list[dict]) -> str:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    out = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        out.append("| " + " | ".join(f"{r[k]:.4g}" if isinstance(r.get(k), float) else str(r.get(k, ""))
                                     for k in keys) + " |")
    return NL.join(out)


def cmd_sanity(args: argparse.Namespace) -> int:
    import numpy as np

    from .e10.theory import bandwidth_hz, sanity_checks

    rows = sanity_checks(q=args.q, n_seeds=args.seeds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r = rows[0]["angle_noise_deg"]
    bw = bandwidth_hz(args.q, float(np.radians(r)) ** 2, 0.01)
    text = (f"# E10 synthetic sanity checks (SIMULATED)\n\nKalman q = {args.q:g} rad^2/s^3, {args.seeds} noise seeds "
            f"per case, yaw angle from the magnetometer (noise {r:.3f} deg), 100 Hz; steady-state -3 dB rate "
            f"bandwidth {bw:.2f} Hz.\n\n{md_table(rows)}\n")
    _write(out / "sanity_synthetic.md", text)
    _write(out / "sanity_synthetic.json", json.dumps(rows, indent=1))
    print(text)
    return 0


def cmd_context(args: argparse.Namespace) -> int:
    from .e10 import context as C

    rows = C.noise_amplification(kf_q=1.0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    C.plot_context(rows, out / "context_noise_gain.png")
    _write(out / "context_noise_gain.md",
           f"# Why spacecraft carry a gyro (SIMULATED)\n\n{C.paragraph(rows)}\n\n{md_table(rows)}\n")
    print(C.paragraph(rows))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .e10 import run as RUN

    try:
        ds = RUN.load_source(args.source, seed=args.seed, noise_scale=args.noise_scale, profile=args.profile,
                             scenario=args.scenario)
    except ImportError as e:
        print(f"source {args.source!r} unavailable: {e} (satsim not installed?)", file=sys.stderr)
        return 2
    rr = RUN.analyse(ds, angle_method=args.angles)
    paths = RUN.write_outputs(rr, Path(args.out), with_context=not args.no_context)
    print(f"[{ds.source}] {RUN.SOURCE_SENTENCE.get(ds.source, '')}")
    print(rr.tradeoff.headline)
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


def cmd_twin(args: argparse.Namespace) -> int:
    """Twin tuning (task 10.11): profile sweep, one-knob sensitivity, fault rehearsal. Private in-process twins."""
    try:
        import satsim  # noqa: F401

        from .e10 import twin as TW
    except ImportError as e:
        print(f"satsim not installed: {e}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    what = ("sweep", "knobs", "faults") if args.what == "all" else (args.what,)
    seeds = tuple(int(s) for s in args.seeds.split(","))
    if "sweep" in what:
        res = TW.sensitivity(seeds=seeds, duration_s=args.duration)
        _write(out / "twin_sensitivity.json", json.dumps(res, indent=1, default=float))
        _write(out / "twin_sensitivity.md", TW.sensitivity_markdown(res))
        TW.plot_sensitivity(res, out / "twin_sensitivity.png")
        print(TW.sensitivity_markdown(res))
    if "knobs" in what:
        rows = TW.one_knob(duration_s=args.duration)
        _write(out / "twin_one_knob.json", json.dumps(rows, indent=1, default=float))
        _write(out / "twin_one_knob.md", "# E10 one-knob twin sensitivity (TWIN)\n\n" + md_table(
            [{k: v for k, v in r.items() if not k.startswith("r_deg")} for r in rows]) + "\n")
        print(md_table([{k: v for k, v in r.items() if not k.startswith("r_deg")} for r in rows]))
    if "faults" in what:
        rows = TW.fault_rehearsal()
        _write(out / "twin_faults.json", json.dumps(rows, indent=1, default=float))
        _write(out / "twin_faults.md", TW.faults_markdown(rows))
        print(TW.faults_markdown(rows))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rateest", description="WSW E10: gyro-less angular rate estimation")
    p.add_argument("--version", action="version", version=f"rateest {__version__}")
    sub = p.add_subparsers(dest="cmd")
    t = sub.add_parser("tradeoff", help="lag-vs-noise sweep of the Kalman q on the SIMULATED E10 protocol")
    t.add_argument("--seed", type=int, default=7)
    t.add_argument("--noise-scale", type=float, default=1.0)
    t.add_argument("--out", default="reports/e10")
    t.add_argument("--stem", default="tradeoff_synthetic")
    t.set_defaults(func=cmd_tradeoff)
    s = sub.add_parser("sanity", help="synthetic sine/step/ramp checks against the steady-state KF theory")
    s.add_argument("--q", type=float, default=1.0)
    s.add_argument("--seeds", type=int, default=8)
    s.add_argument("--out", default="reports/e10")
    s.set_defaults(func=cmd_sanity)
    c = sub.add_parser("context", help="noise amplification by differentiation vs a rate gyro (figure + paragraph)")
    c.add_argument("--out", default="reports/e10")
    c.set_defaults(func=cmd_context)
    r = sub.add_parser("run", help="end-to-end E10 run on one source: trade-off, figures and a 2-page report")
    r.add_argument("--source", default="synthetic", help="synthetic | satsim | csv:<path> (CSV or JSONL log)")
    r.add_argument("--out", default="reports/e10")
    r.add_argument("--angles", default="accel_mag", choices=("accel_mag", "quaternion"),
                   help="angle measurement: our accel/mag angles (default) or the chip's M4G quaternion")
    r.add_argument("--seed", type=int, default=None, help="synthetic seed (default 7) or satsim scenario seed")
    r.add_argument("--noise-scale", type=float, default=1.0, help="synthetic noise multiplier")
    r.add_argument("--profile", default=None, help="satsim device profile (nominal, quiet, harsh, worst)")
    r.add_argument("--scenario", default=None, help="satsim scenario YAML (default: satsim's e10 scenario)")
    r.add_argument("--no-context", action="store_true", help="skip the noise-amplification context paragraph")
    r.set_defaults(func=cmd_run)
    w = sub.add_parser("twin", help="twin tuning on private satsim twins: profile sweep, one-knob, fault rehearsal")
    w.add_argument("what", nargs="?", default="all", choices=("all", "sweep", "knobs", "faults"))
    w.add_argument("--seeds", default="101,102,103")
    w.add_argument("--duration", type=float, default=None, help="shorten the scenario (s); default: full 42 s")
    w.add_argument("--out", default="reports/e10_twin")
    w.set_defaults(func=cmd_twin)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "cmd", None):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
