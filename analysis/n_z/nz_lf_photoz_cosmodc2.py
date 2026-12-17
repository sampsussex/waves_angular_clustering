"""
n(z) per magnitude slice: the LF model used for the WAVES Limber analysis,
against the WAVES photometric-redshift n(z) and the CosmoDC2 mock.

One row of six panels (full page width), one per w(theta) slice:
    16-17.5, 17.5-18.5, 18.5-19.5, 19.5-20.5, 20.5-21.25, 21.25-22

 - LF (line + 1 sigma band): exactly the n(z) limber_scaling_tests.py uses:
   AASDH GAMA VISTA-Z LF with its quoted errors, K = 0, flat LCDM with
   Om = 0.3 (h = 1 units), z grid 0.001-3, 200 parameter draws with
   seed 42; the band is the 16-84 per cent range of the draws.
 - WAVES photo-z (filled points): WAVES-N, zphot_invar, cut on mag_Zt, with
   the standard quality masks (mask, starmask, ghostmask, duplicate, no
   artefacts) and stargal == 'galaxy'. Errors are Poisson.
 - CosmoDC2 (open points): redshift_true, cut on mag_true_z_lsst, inside the
   RA/Dec box used for the clustering (xi_r/cosmodc2_common.py). Errors are
   Poisson. Skipped, with a note, if the table is not found.

Every curve is normalised to unit area over all redshifts (the histograms by
the total number of galaxies in the slice, including any beyond the plotted
range), so this compares shapes only. Each panel runs from z = 0 to where the
LF upper band falls to 1 per cent of its peak; the histograms use 30 bins
across that range. A table of counts and median redshifts is printed.

Usage:
    python nz_lf_photoz_cosmodc2.py
    python nz_lf_photoz_cosmodc2.py --cosmodc2 /path/to/cosmodc2_zlt22p5.parquet
    python nz_lf_photoz_cosmodc2.py --photoz /path/to/WAVES-N_Photoz_...parquet
    python nz_lf_photoz_cosmodc2.py --no-cosmodc2
Output: plots/n_z/nz_lf_photoz_cosmodc2.pdf
"""
import os
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

_ANALYSIS = Path(globals().get('__file__', Path.cwd() / '_')).resolve().parents[1]
sys.path.insert(0, str(_ANALYSIS))
sys.path.insert(0, str(_ANALYSIS / 'angular_clustering'))
sys.path.insert(0, str(_ANALYSIS / 'xi_r'))
from common.paths import topic_paths  # noqa: E402
from common.style import (PAGE_W, use_mnras_style, mag_label,  # noqa: E402
                          slice_colours, no_grid)
from limber_scaling_tests import aasdh_gama_lf, _DefaultFlatLCDM  # noqa: E402
import cosmodc2_common as dc2  # noqa: E402

PLOT_DIR = topic_paths('n_z')[0]

PHOTOZ_PATH = ('/Users/sp624AA/Downloads/qmost_spv/'
               'WAVES-N_Photoz_Combined_Sabine Bellstedt_v3.parquet')
PHOTOZ_COL = 'zphot_invar'
COSMODC2_PATH = '/Users/sp624AA/Downloads/mocks/cosmodc2/cosmodc2_zlt22p5.parquet'

MAG_BINS = [(16.0, 17.5), (17.5, 18.5), (18.5, 19.5),
            (19.5, 20.5), (20.5, 21.25), (21.25, 22.0)]

# LF n(z): same settings as limber_scaling_tests.py
Z_GRID = (1e-3, 3.0, 600)
N_LF_DRAWS, LF_SEED = 200, 42

N_HIST = 30          # histogram bins across each panel's z range
Z_PLOT = 2.0         # largest upper edge of a panel's z range


def label(lo, hi):
    return f'{lo:g}<Z<{hi:g}'


def panel_zmax(z, q84):
    """Upper z of a panel: where the LF upper band has fallen to 1% of its
    peak, +5%, rounded up to 0.1 (at most Z_PLOT)."""
    zr = z[q84 > 0.01 * q84.max()][-1]
    return min(Z_PLOT, np.ceil(1.05 * zr * 10) / 10)


# ---------------------------------------------------------------------------
def lf_nz(bins):
    """{bin: (p, q16, q84)} on the z grid, normalised to unit area."""
    lf, cosmo = aasdh_gama_lf(), _DefaultFlatLCDM()
    z = np.linspace(*Z_GRID)
    dm, dV = cosmo.distmod(z), cosmo.dVdz_deg2(z)
    draws = lf.draws(N_LF_DRAWS, np.random.default_rng(LF_SEED))
    trapz = getattr(np, 'trapezoid', None) or np.trapz

    def norm(d):
        return d / trapz(d, z)

    out = {}
    for lo, hi in bins:
        p = norm(lf.dNdz(z, lo, hi, dm, dV, kcorr=0.0))
        D = np.array([norm(lf.dNdz(z, lo, hi, dm, dV, q, 0.0)) for q in draws])
        q16, q84 = np.percentile(D, [16, 84], axis=0)
        out[(lo, hi)] = (p, q16, q84)
    return z, out


def load_photoz(path):
    cols = ['mag_Zt', PHOTOZ_COL, 'mask', 'starmask', 'ghostmask',
            'duplicate', 'class', 'stargal']
    df = pd.read_parquet(path, columns=cols)
    n0 = len(df)
    ok = ((df['mask'] == 0) & (df['starmask'] == 0) & (df['ghostmask'] == 0)
          & (df['duplicate'] == 0) & (df['class'] != 'artefact')
          & (df['stargal'].astype(str).str.strip().str.lower() == 'galaxy')
          & np.isfinite(df['mag_Zt']) & np.isfinite(df[PHOTOZ_COL]))
    df = df.loc[ok]
    print(f'WAVES-N photo-z: {n0} rows -> {len(df)} clean galaxies')
    return df['mag_Zt'].to_numpy(float), df[PHOTOZ_COL].to_numpy(float)


def load_cosmodc2(path):
    df = dc2.load_data(path, dc2.MAG_COL, with_z=True)
    df = dc2.Footprint().cut(df)
    return df[dc2.MAG_COL].to_numpy(float), df[dc2.Z_COL].to_numpy(float)


def hist_nz(mag, z, lo, hi, edges):
    """Unit-area n(z) histogram (normalised by all galaxies in the slice)
    with Poisson errors; also returns the count and median z."""
    zs = z[(mag >= lo) & (mag < hi)]
    n_tot = len(zs)
    if n_tot == 0:
        return None
    N, _ = np.histogram(zs, edges)
    dz = np.diff(edges)
    return dict(zc=0.5 * (edges[1:] + edges[:-1]), p=N / (n_tot * dz),
                err=np.sqrt(N) / (n_tot * dz), n=n_tot, zmed=np.median(zs))


# ---------------------------------------------------------------------------
def draw(z, lf, sources, bins, width=PAGE_W, height=2.1, ms=2.2):
    """sources: list of (name, {bin: hist}, marker style dict)."""
    colours = slice_colours([label(*b) for b in bins])
    fig, axes = plt.subplots(1, len(bins), figsize=(width, height))
    for ax, b in zip(axes, bins):
        c = colours[label(*b)]
        p, q16, q84 = lf[b]
        ax.fill_between(z, q16, q84, color=c, alpha=0.35, lw=0)
        ax.plot(z, p, color=c, lw=1.0, label='LF')
        ymax = p.max()
        zhi = panel_zmax(z, q84)
        for name, hists, style in sources:
            h = hists.get(b)
            if h is None:
                continue
            k = h['p'] > 0
            ax.errorbar(h['zc'][k], h['p'][k], yerr=h['err'][k], ms=ms,
                        elinewidth=0.6, capsize=0, ls='', label=name, **style)
            ymax = max(ymax, h['p'][h['zc'] < zhi].max())
        ax.set_xlim(0, zhi)
        ax.set_ylim(0, 1.12 * ymax)
        ax.set_title(mag_label(label(*b)), fontsize='small', pad=3)
        ax.set_xlabel(r'$z$')
        ax.xaxis.set_major_locator(MaxNLocator(3, prune='upper'))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize='x-small')
        no_grid(ax)
    axes[0].set_ylabel(r'$p(z)$')
    # one legend row above the panels; the LF entry is shown in grey because
    # its colour changes from panel to panel
    h, l = axes[0].get_legend_handles_labels()
    h[0] = plt.Line2D([], [], color='0.4', lw=1.0)
    fig.legend(h, ['LF ($1\\sigma$)'] + l[1:], loc='upper center', ncol=len(h),
               fontsize='x-small', frameon=False, handlelength=1.5,
               columnspacing=1.5, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.18, top=0.80,
                        wspace=0.28)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--photoz', default=PHOTOZ_PATH)
    ap.add_argument('--cosmodc2', default=COSMODC2_PATH)
    ap.add_argument('--no-cosmodc2', action='store_true')
    ap.add_argument('--out', default=str(PLOT_DIR / 'nz_lf_photoz_cosmodc2.pdf'))
    ap.add_argument('--no-tex', action='store_true')
    a = ap.parse_args(argv)

    use_mnras_style(use_tex=not a.no_tex)
    z, lf = lf_nz(MAG_BINS)
    edges = {b: np.linspace(0.0, panel_zmax(z, lf[b][2]), N_HIST + 1)
             for b in MAG_BINS}

    sources = []
    mag, zp = load_photoz(a.photoz)
    sources.append(('WAVES photo-$z$',
                    {b: hist_nz(mag, zp, *b, edges[b]) for b in MAG_BINS},
                    dict(fmt='o', color='k', mec='k')))
    if not a.no_cosmodc2:
        if os.path.exists(a.cosmodc2):
            mag, zd = load_cosmodc2(a.cosmodc2)
            sources.append(('CosmoDC2',
                            {b: hist_nz(mag, zd, *b, edges[b]) for b in MAG_BINS},
                            dict(fmt='s', color='C0', mfc='white', mew=0.7)))
        else:
            print(f'CosmoDC2 table not found at {a.cosmodc2}; plotting '
                  'without it (pass --cosmodc2 PATH)')

    print('slice           LF z_med   ' + '   '.join(
        f'{n.replace("$", ""):>14} (N, z_med)' for n, _, _ in sources))
    for b in MAG_BINS:
        p = lf[b][0]
        c = np.concatenate([[0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(z))])
        row = f'{label(*b):>13}   {np.interp(0.5, c / c[-1], z):6.3f}'
        for name, hists, _ in sources:
            h = hists[b]
            row += (f'   {h["n"]:>10d}  {h["zmed"]:6.3f}' if h
                    else '          -       -')
        print(row)

    fig = draw(z, lf, sources, MAG_BINS)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
