"""Matplotlib helpers (headless 'Agg' backend; matplotlib is imported lazily so the core imports without it)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def figure(nrows: int = 1, ncols: int = 1, size: tuple[float, float] = (8.0, 4.5), **kw: Any):
    plt = _plt()
    return plt.subplots(nrows, ncols, figsize=size, **kw)


def save(fig, path: str | Path, label: str | None = None) -> Path:
    """Save a figure; ``label`` (e.g. 'SIMULATED via satsim') is stamped in the lower-left corner."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if label:
        fig.text(0.005, 0.005, label, fontsize=7, color="0.35", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(p, dpi=110)
    _plt().close(fig)
    return p


def shade_mask(ax, t: Sequence[float], mask: Sequence[bool], color: str = "0.85", label: str | None = None) -> None:
    """Shade the spans of ``t`` where ``mask`` is True (used to show excluded samples)."""
    import numpy as np

    ta = np.asarray(t, float)
    m = np.asarray(mask, bool)
    if ta.size == 0 or not m.any():
        return
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    first = True
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(ta[a], ta[min(b, ta.size) - 1], color=color, lw=0, label=label if first else None)
        first = False
