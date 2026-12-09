"""Figure generation for the paper and the dashboard.

Every figure is built from the JSON files in ``artifacts/results/``, never from
numbers typed by hand. If a result file is missing the corresponding figure is
skipped with a warning rather than failing the run, so a partial pipeline still
produces everything it legitimately can.
"""

from fedphish.viz.figures import BUILDERS, RESULT_FILES, generate_all
from fedphish.viz.style import (
    AVAILABLE,
    DOUBLE_COLUMN_WIDTH,
    PALETTE,
    SINGLE_COLUMN_WIDTH,
    TIER_COLORS,
    apply_style,
    figure_context,
    save,
    series_style,
)

__all__ = [
    "AVAILABLE",
    "BUILDERS",
    "DOUBLE_COLUMN_WIDTH",
    "PALETTE",
    "RESULT_FILES",
    "SINGLE_COLUMN_WIDTH",
    "TIER_COLORS",
    "apply_style",
    "figure_context",
    "generate_all",
    "save",
    "series_style",
]
