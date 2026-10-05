"""Command line: ``rateest`` (see README for the full list).

    rateest tradeoff [--seed N] [--noise-scale K] [--out DIR]     task 10.5: lag-vs-noise sweep on SIMULATED data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _write_tradeoff(res, out: Path, stem: str) -> dict[str, Path]:
    from .e10 import tradeoff as TR

    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / f"{stem}.json", "md": out / f"{stem}.md", "png": out / f"{stem}.png"}
    paths["json"].write_text(json.dumps(TR.to_json(res), indent=1, default=float), encoding="utf-8")
    paths["md"].write_text(f"# E10 lag-versus-noise trade-off ({res.source})\n\n{res.headline}\n\n"
                           f"{TR.table_markdown(res)}\n", encoding="utf-8")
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
