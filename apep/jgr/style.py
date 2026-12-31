"""
JGR-Style Matplotlib Configuration

Provides AGU/JGR-compliant figure styling using SciencePlots.
Reference: https://www.agu.org/publications/authors/journals/text-graphics-requirements
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import scienceplots

JGR_FIG_SIZES = {
    "single": (3.35, 2.5),      # 8.5 cm single column
    "double": (7.08, 4.5),      # 18 cm double column  
    "onehalf": (4.72, 3.5),     # 12 cm 1.5 column
    "full": (7.08, 5.5),        # Full page width
    "square": (3.35, 3.35),     # Square
    "tall": (3.35, 4.0),        # Taller single column
}

JGR_COLORS = {
    "foF2": "#1f77b4",      # blue
    "foE": "#d62728",       # red  
    "hmF2": "#9467bd",      # purple (changed from green for better contrast)
    "hEs": "#ff7f0e",       # orange
    "hmE": "#2ca02c",       # green (for hmE)
    "background": "#7f7f7f", # gray
}

JGR_LINESTYLES = {
    "solid": "-",
    "dashed": "--",
    "dotted": ":",
    "dashdot": "-.",
}


def apply_jgr_style(
    style: str = "science",
    font_family: str = "sans-serif",
    font: str = "Helvetica",
    fontsize: int = 8,
    tick_size: int = 7,
    line_width: float = 1.2,
    figure_size: str = "single",
):
    """
    Apply JGR-compliant style to matplotlib figures.
    
    Parameters
    ----------
    style : str
        Base style from SciencePlots (default: "science")
    font : str
        Primary font (default: "Helvetica" - JGR standard)
    fontsize : int
        Base font size in points (default: 8)
    tick_size : int
        Tick label size (default: 7)
    line_width : float
        Default line width (default: 1.2 pt)
    figure_size : str
        Figure size preset from JGR_FIG_SIZES
    """
    plt.style.use(["science", "ieee"])
    
    plt.rcParams["font.family"] = font_family
    plt.rcParams["font.sans-serif"] = [
        font,
        "Arial",
        "DejaVu Sans",
        "Lucida Grande",
        "Verdana",
    ]
    plt.rcParams["font.weight"] = "normal"
    
    mpl.rcParams.update({
        "font.size": fontsize,
        "xtick.labelsize": tick_size,
        "ytick.labelsize": tick_size,
        "axes.labelsize": fontsize + 1,
        "axes.titlesize": fontsize + 2,
        "legend.fontsize": fontsize,
        "figure.titlesize": fontsize + 2,
        
        "lines.linewidth": line_width,
        "axes.linewidth": 0.8,
        
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        
        "axes.labelweight": "normal",
        "axes.titleweight": "normal",
        
        "figure.dpi": 150,
        "savefig.dpi": 300,
        
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        
        "axes.formatter.limits": (-3, 4),
        "axes.formatter.useoffset": True,
        "axes.formatter.use_mathtext": True,
        
        "legend.frameon": False,
        "legend.framealpha": 0.0,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.5,
        
        "svg.fonttype": "none",
    })
    
    return figure_size_to_inches(figure_size)


def figure_size_to_inches(size_name: str) -> tuple:
    """Convert figure size name to (width, height) in inches."""
    return JGR_FIG_SIZES.get(size_name, JGR_FIG_SIZES["single"])


def setup_jgr_figure(
    nrows: int = 1,
    ncols: int = 1,
    size_preset: str = "single",
    **kwargs
) -> tuple:
    """
    Create a JGR-compliant figure and axes.
    
    Returns
    -------
    fig, axes : tuple
        Matplotlib figure and axes objects
    """
    size = figure_size_to_inches(size_preset)
    fig_width = size[0] * ncols + 0.5 * (ncols - 1)
    fig_height = size[1] * nrows + 0.3 * (nrows - 1)
    
    fig, ax = plt.subplots(
        nrows, ncols,
        figsize=(fig_width, fig_height),
        **kwargs
    )
    return fig, ax


def save_jgr_figure(fig, filename: str, dpi: int = 300):
    """Save figure in both PNG and PDF formats for publication."""
    import os
    from pathlib import Path
    
    path = Path(filename)
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    print(f"Saved: {path.with_suffix('.png')} and {path.with_suffix('.pdf')}")


def jgr_color(palette: str = "default") -> dict:
    """Return JGR color palettes."""
    if palette == "default":
        return JGR_COLORS.copy()
    elif palette == "ionospheric":
        return {
            "foF2": "#1f77b4",
            "foE": "#d62728", 
            "hmF2": "#9467bd",
            "hEs": "#ff7f0e",
            "hmE": "#2ca02c",
            "NmF2": "#e377c2",
            "hmF1": "#17becf",
        }
    elif palette == "doppler":
        return {
            "Vx": "#d62728",
            "Vy": "#1f77b4",
            "Vz": "#2f4f4f",
            "Hb": "#9467bd",
            "Ht": "#8c564b",
            "Hmid": "#17becf",
        }
    elif palette == "contour":
        return {
            "primary": "plasma",
            "secondary": "viridis",
            "tertiary": "cmo.deep",
        }
    return JGR_COLORS


def apply_jgr_panel_label(ax, label: str, position: str = "upper left", 
                          offset: tuple = (-0.08, 0.02)):
    """Add panel label (A), (B), etc. to axes."""
    if position == "upper left":
        x, y = offset[0], 1 - offset[1]
        ha, va = "left", "top"
    elif position == "upper right":
        x, y = 1 + offset[0], 1 - offset[1]
        ha, va = "left", "top"
    elif position == "lower left":
        x, y = offset[0], offset[1]
        ha, va = "left", "bottom"
    else:
        x, y = 1 + offset[0], offset[1]
        ha, va = "left", "bottom"
    
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=7, fontweight="bold", ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", 
                      edgecolor="none", alpha=0.8))


if __name__ == "__main__":
    fig, ax = plt.subplots()
    apply_jgr_style()
    ax.plot([1, 2, 3], [1, 2, 3], label="Test")
    ax.set_xlabel("X axis")
    ax.set_ylabel("Y axis")
    ax.legend()
    plt.show()