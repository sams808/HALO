"""rcParams bundles of the figure styles (Publication / Presentation / Poster)."""
from __future__ import annotations

from typing import Dict

STYLE_PRESETS: Dict[str, Dict] = {
    "Publication": {
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.8, "lines.linewidth": 1.0,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "axes.grid": False,
    },
    "Presentation": {
        "font.size": 14, "axes.labelsize": 16, "axes.titlesize": 16,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
        "axes.linewidth": 1.2, "lines.linewidth": 2.0,
        "xtick.direction": "out", "ytick.direction": "out", "axes.grid": True,
    },
    "Poster": {
        "font.size": 18, "axes.labelsize": 20, "axes.titlesize": 22,
        "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 16,
        "axes.linewidth": 1.6, "lines.linewidth": 2.5,
        "xtick.direction": "out", "ytick.direction": "out", "axes.grid": False,
    },
}
