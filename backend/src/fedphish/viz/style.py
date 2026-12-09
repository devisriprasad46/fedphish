"""Publication figure styling.

Every figure in this project is produced through these helpers so that the whole
set is visually consistent -- one type family, one palette, one set of column
widths. Reviewers notice inconsistency, and a figure set that looks assembled
from several sources reads as unfinished work.

Design decisions and their reasons
----------------------------------
**Column widths.** IEEE two-column templates give 3.5 inches for a single column
and 7.16 inches for a full-width figure. Drawing at those widths means the figure
is placed at 100% scale, so its fonts render at exactly the size chosen here
instead of being shrunk by the typesetter into illegibility.

**Palette.** Colours are drawn from a colour-blind-safe set and every categorical
series is additionally distinguished by marker shape and line style, so the
figures survive greyscale printing. Roughly one reader in twelve cannot separate
red from green.

**Type.** A serif family at 8-9pt matches IEEE body text. Sans-serif labels next
to serif body text is the most common giveaway of a rushed figure.

The module degrades gracefully: if matplotlib is missing, ``AVAILABLE`` is False
and callers skip figure generation rather than crashing a training run.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

try:  # pragma: no cover - exercised implicitly by the runner
    import matplotlib

    matplotlib.use("Agg")  # headless: no display server needed on a server or CI box
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    AVAILABLE = True
except Exception:  # pragma: no cover
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    Figure = object  # type: ignore[assignment,misc]
    AVAILABLE = False


# ----------------------------------------------------------------- geometry
SINGLE_COLUMN_WIDTH = 3.5
DOUBLE_COLUMN_WIDTH = 7.16
DEFAULT_HEIGHT = 2.6


# ------------------------------------------------------------------ palette
# Okabe-Ito, the standard colour-blind-safe qualitative palette.
PALETTE: Dict[str, str] = {
    "ours": "#0072B2",
    "prior": "#D55E00",
    "centralized": "#009E73",
    "local": "#CC79A7",
    "baseline": "#56B4E9",
    "neutral": "#666666",
    "accent": "#E69F00",
    "warn": "#F0E442",
    "muted": "#BBBBBB",
}

SERIES_COLORS: List[str] = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#8C564B",
    "#666666",
]

MARKERS: List[str] = ["o", "s", "^", "D", "v", "P", "X", "*"]
LINESTYLES: List[str] = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]

# Tier colours are ordered by acquisition cost: cheap and safe through expensive.
TIER_COLORS: Dict[int, str] = {0: "#009E73", 1: "#E69F00", 2: "#D55E00"}


def series_style(index: int) -> Dict[str, object]:
    """Colour, marker and line style for the n-th series.

    Varying all three together is what keeps the figures readable in greyscale.
    """
    return {
        "color": SERIES_COLORS[index % len(SERIES_COLORS)],
        "marker": MARKERS[index % len(MARKERS)],
        "linestyle": LINESTYLES[index % len(LINESTYLES)],
    }


def apply_style(dpi: int = 320) -> None:
    """Install the project-wide matplotlib defaults."""
    if not AVAILABLE:
        return
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": dpi,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman", "serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "legend.frameon": False,
            "legend.handlelength": 1.8,
            "legend.columnspacing": 1.0,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.4,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.0,
            "lines.markeredgewidth": 0.0,
            "errorbar.capsize": 2.5,
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": 0.03,
            "figure.constrained_layout.w_pad": 0.03,
        }
    )


def new_figure(
    width: float = SINGLE_COLUMN_WIDTH,
    height: float = DEFAULT_HEIGHT,
    nrows: int = 1,
    ncols: int = 1,
    **kwargs,
):
    """Create a correctly sized figure and axes grid."""
    if not AVAILABLE:
        raise RuntimeError("matplotlib is not installed")
    return plt.subplots(nrows=nrows, ncols=ncols, figsize=(width, height), **kwargs)


def annotate_value(axis, x: float, y: float, text: str, offset: Tuple[float, float] = (0, 4)) -> None:
    """Place a small value label above a point."""
    axis.annotate(
        text,
        xy=(x, y),
        xytext=offset,
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color="#333333",
    )


def shorten(label: str, limit: int = 22) -> str:
    """Trim a long series label so tick text stays legible."""
    text = str(label)
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "\u2026"


def save(figure, path: Path, also_pdf: bool = True) -> List[Path]:
    """Write a figure as PNG, and as PDF for camera-ready vector output."""
    if not AVAILABLE:
        return []
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = [path]
    figure.savefig(path)
    if also_pdf:
        pdf_path = path.with_suffix(".pdf")
        figure.savefig(pdf_path)
        written.append(pdf_path)
    plt.close(figure)
    return written


@contextmanager
def figure_context(
    path: Path,
    width: float = SINGLE_COLUMN_WIDTH,
    height: float = DEFAULT_HEIGHT,
    nrows: int = 1,
    ncols: int = 1,
    also_pdf: bool = True,
    **kwargs,
) -> Iterator[Tuple[object, object]]:
    """Create, yield, then save and close a figure.

    Using a context manager guarantees the figure is closed even when the drawing
    code raises, which matters in a long run that produces dozens of figures.
    """
    figure, axes = new_figure(width=width, height=height, nrows=nrows, ncols=ncols, **kwargs)
    try:
        yield figure, axes
    finally:
        save(figure, path, also_pdf=also_pdf)


def legend_below(figure, axis, ncol: int = 3, y: float = -0.02) -> None:
    """Put a shared legend beneath the axes instead of covering the data."""
    handles, labels = axis.get_legend_handles_labels()
    if handles:
        figure.legend(
            handles,
            labels,
            loc="lower center",
            ncol=ncol,
            bbox_to_anchor=(0.5, y),
        )


def percent_axis(axis, which: str = "y") -> None:
    """Format an axis as percentages."""
    if not AVAILABLE:
        return
    from matplotlib.ticker import FuncFormatter

    formatter = FuncFormatter(lambda v, _: f"{100.0 * v:.0f}%")
    if which == "y":
        axis.yaxis.set_major_formatter(formatter)
    else:
        axis.xaxis.set_major_formatter(formatter)


def zoomed_ylim(axis, values: Sequence[float], pad: float = 0.15, floor: Optional[float] = None) -> None:
    """Zoom the y-axis to the data range.

    Accuracy differences between good models live in the third decimal place. A
    bar chart anchored at zero renders them invisible, so we zoom -- and because
    a zoomed axis can mislead, callers always keep the axis labelled and ticked
    so the reader can see the range being shown.
    """
    finite = [float(v) for v in values if v is not None and float(v) == float(v)]
    if not finite:
        return
    low, high = min(finite), max(finite)
    span = max(high - low, 1e-6)
    lower = low - pad * span
    if floor is not None:
        lower = max(lower, floor)
    axis.set_ylim(lower, high + pad * span)


__all__ = [
    "AVAILABLE",
    "DEFAULT_HEIGHT",
    "DOUBLE_COLUMN_WIDTH",
    "LINESTYLES",
    "MARKERS",
    "PALETTE",
    "SERIES_COLORS",
    "SINGLE_COLUMN_WIDTH",
    "TIER_COLORS",
    "annotate_value",
    "apply_style",
    "figure_context",
    "legend_below",
    "new_figure",
    "percent_axis",
    "save",
    "series_style",
    "shorten",
    "zoomed_ylim",
]
