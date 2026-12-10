"""
Shared publication-quality matplotlib styling for JGR: Atmospheres figures.
Matches Figure 1 serif/STIX typography across all figures.
"""
import matplotlib.pyplot as plt


def apply_jgr_style(base_fontsize: int = 13) -> None:
    """Apply consistent Times/STIX serif styling and figure defaults."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Liberation Serif",
            "Nimbus Roman",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize + 1,
        "axes.labelsize": base_fontsize,
        "xtick.labelsize": base_fontsize - 1,
        "ytick.labelsize": base_fontsize - 1,
        "legend.fontsize": base_fontsize - 2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def add_panel_label(ax, label: str, x: float = 0.0, y: float = 1.03, fontsize: int = 13) -> None:
    """Add a consistent bold panel label (e.g., 'a)', 'b)') above the top-left of an axes."""
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        va="bottom",
        ha="left",
    )
