"""The project plot style (from limber_scaling_tests.py), shared by all scripts.

style1 is the base style; the MNRAS overrides are layered on top (16pt fonts
and 3pt lines are far too big at a 3.3in column width). Figures meant for the
paper should be sized with COL_W / PAGE_W.

    from common.style import use_mnras_style, COL_W, PAGE_W
    use_mnras_style()              # mathtext with Computer Modern
    use_mnras_style(use_tex=True)  # real LaTeX (falls back if no latex)

use_tex is off by default because free-form labels (file tags with '_',
'%', ...) break LaTeX; the paper-figure modules turn it on explicitly.
"""
import re
import shutil
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
style1 = {
    'lines.linewidth': 3, 'lines.antialiased': True,
    'text.usetex': False, 'font.size': 16.0, 'font.family': 'serif',
    'axes.linewidth': 1, 'axes.titlesize': 'x-large', 'axes.labelsize': 'large',
    'axes.spines.top': True, 'axes.spines.right': True,
    'xtick.major.size': 6, 'xtick.minor.size': 4,
    'xtick.major.width': 1.5, 'xtick.minor.width': 1.5,
    'xtick.major.pad': 6, 'xtick.minor.pad': 6,
    'xtick.labelsize': 'medium', 'xtick.direction': 'in', 'xtick.top': True,
    'ytick.major.size': 6, 'ytick.minor.size': 4,
    'ytick.major.width': 1.5, 'ytick.minor.width': 1.5,
    'ytick.major.pad': 6, 'ytick.minor.pad': 6,
    'ytick.labelsize': 'medium', 'ytick.direction': 'in', 'ytick.right': True,
    'legend.fancybox': True, 'legend.fontsize': 'large',
    'legend.scatterpoints': 5, 'legend.loc': 'best',
    'figure.titlesize': 'large',
    'image.cmap': 'inferno', 'image.origin': 'lower',
    'savefig.format': 'png',
}

# MNRAS: 9pt body text, 240pt column, 504pt page. Text in figures should be
# ~7-9pt at printed size, so style1 is scaled down to suit.
COL_W = 240 / 72.27     # 3.32 in, single column
PAGE_W = 504 / 72.27    # 6.97 in, full page width

mnras = {
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 7, 'legend.numpoints': 1,
    'legend.handlelength': 1.5, 'legend.handletextpad': 0.4,
    'legend.borderpad': 0.3, 'legend.labelspacing': 0.25,
    'legend.columnspacing': 0.8, 'legend.framealpha': 0.9,
    'lines.linewidth': 1.2, 'lines.markersize': 3, 'errorbar.capsize': 0,
    'axes.linewidth': 0.8,
    'xtick.major.size': 4, 'xtick.minor.size': 2,
    'ytick.major.size': 4, 'ytick.minor.size': 2,
    'xtick.major.width': 0.8, 'xtick.minor.width': 0.6,
    'ytick.major.width': 0.8, 'ytick.minor.width': 0.6,
    'xtick.major.pad': 3, 'xtick.minor.pad': 3,
    'ytick.major.pad': 3, 'ytick.minor.pad': 3,
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
}


def use_mnras_style(use_tex=False):
    """Apply style1 + MNRAS overrides. Falls back to mathtext if no latex.
    Returns whether LaTeX is in use."""
    if use_tex and shutil.which('latex') is None:
        print('latex not found on PATH -> falling back to mathtext')
        use_tex = False
    plt.rcParams.update(style1)
    plt.rcParams.update(mnras)
    plt.rcParams.update({'text.usetex': use_tex, 'mathtext.fontset': 'cm',
                         'axes.formatter.use_mathtext': True,
                         'font.serif': ['Computer Modern Roman', 'cmr10',
                                        'DejaVu Serif']})
    return use_tex

def use_style1():
    """Apply style1 only (no MNRAS overrides)."""
    plt.rcParams.update(style1)

# ---------------------------------------------------------------------------
# Labels and colours for magnitude slices
# ---------------------------------------------------------------------------
_MAG_RE = re.compile(r'([-\d.]+)\s*<\s*([A-Za-z]+)\s*<\s*([-\d.]+)')


def mag_label(label):
    """'16<Z<17.5' -> '$16 < Z < 17.5$', 'Z<21.1' -> '$Z < 21.1$'
    (a bare '<' renders wrongly in LaTeX). Other text is returned as is."""
    s = str(label)
    m = _MAG_RE.search(s)
    if m:
        lo, band, hi = m.groups()
        return rf'${lo} < {band} < {hi}$'
    if '$' in s or '<' not in s:
        return s
    return '$' + s.replace('<', ' < ') + '$'


def _mag_lo(label):
    m = _MAG_RE.search(str(label))
    return float(m.group(1)) if m else np.inf


def sort_labels(labels):
    """Unique labels sorted by the bright magnitude edge."""
    return sorted(set(labels), key=lambda l: (_mag_lo(l), str(l)))


def slice_colours(labels, cmap='inferno', lo=0.1, hi=0.8):
    """One colour per slice (sorted by magnitude), shared by all figures.
    lo/hi trim the near-black / near-white ends of the colour map."""
    labels = sort_labels(labels)
    cm = plt.get_cmap(cmap)
    xs = np.linspace(lo, hi, max(len(labels), 1))
    return {l: cm(x) for l, x in zip(labels, xs)}


def relabel_legend(ax, **kw):
    """Rebuild an axis legend with magnitude-slice labels only."""
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, [mag_label(l) for l in labels], **kw)


def no_grid(*axes):
    for a in axes:
        if a is not None:
            a.grid(False)
