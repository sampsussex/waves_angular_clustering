"""
Angular correlation function w(theta) for the Magneticum lightcone mock.

 - Magnitude bins on `mdust_z` (dust-attenuated; see MAG_COL):
        16 < m < 17.5,  17.5 < m < 18.5,  18.5 < m < 19.5,
        19.5 < m < 20.5, 20.5 < m < 21.25, 21.25 < m < 22
 - Randoms: uniform on the sky inside the RA/Dec rectangle given by the
   min/max of the catalogue (uniform in sin(dec) to correct for area).
 - Landy-Szalay estimator (TreeCorr NNCorrelation) + delete-one jackknife
   errors using TreeCorr patches (KMeans regions on the sphere, built from
   the data; randoms are assigned to the same patch centres).

Dependencies:  pip install treecorr pandas pyarrow numpy

Usage:
    python w_theta_magneticum.py   # -> $WAVES_DATA/magnet_w_theta
"""

import os
import argparse
import numpy as np
import pandas as pd
import treecorr

# --- shared project setup (analysis/common): repo paths
import sys
from pathlib import Path
sys.path.insert(0, str(Path(globals().get('__file__', Path.cwd() / '_'))
                       .resolve().parents[1]))
from common.paths import DATA_DIR, topic_paths  # noqa: E402
PLOT_DIR, RESULTS_DIR, plot_path, results_path = topic_paths('xi_r')
# ---------------------------------------------------------------------------

PARQUET = '/mnt/lustre/projects/astro/general/sp624/magneticum/galaxies.parquet'
# Parquet magnitudes are already AB (rest-frame r-K ~ 0.95, J-K ~ 0 for
# massive galaxies), with no k-correction (kcorr_z = 0). m_z has NO dust;
# mdust_z = m_z + A_z. mdust_z reproduces the GAMA-LF Z counts and n(z) of
# the WAVES slices; m_z gives ~1.4x too many galaxies.
MAG_COL = 'mdust_z'
MAG_OFFSET = 0.0       # added to MAG_COL before cutting (tests only)

MAG_BINS = [
    (16.0, 17.5),
    (17.5, 18.5),
    (18.5, 19.5),
    (19.5, 20.5),
    (20.5, 21.25),
    (21.25, 22.0),
]


def get_rectangle(ra, dec):
    """Min/max rectangle; RA measured relative to the circular mean so a
    field straddling RA = 0/360 still works."""
    ra = np.asarray(ra, dtype=np.float64)
    r = np.radians(ra)
    ra_ref = np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360
    ra_rel = ((ra - ra_ref + 180.0) % 360.0) - 180.0
    return dict(ra_ref=ra_ref, rel_min=ra_rel.min(), rel_max=ra_rel.max(),
                dec_min=float(np.min(dec)), dec_max=float(np.max(dec)))


def sample_randoms_uniform(n, box, rng):
    ra_rel = rng.uniform(box['rel_min'], box['rel_max'], n)
    ra = (ra_rel + box['ra_ref']) % 360.0
    s0 = np.sin(np.radians(box['dec_min']))
    s1 = np.sin(np.radians(box['dec_max']))
    dec = np.degrees(np.arcsin(rng.uniform(s0, s1, n)))
    return ra, dec


def make_nn(theta_min, theta_max, nbins, bin_slop, nthreads):
    """Log-spaced angular bins in degrees, jackknife variance from patches."""
    kw = dict(min_sep=theta_min, max_sep=theta_max, nbins=nbins,
              sep_units='deg', bin_type='Log', bin_slop=bin_slop,
              var_method='jackknife', num_threads=nthreads)
    try:
        # 'match' weighting of cross-patch pairs is the more accurate
        # jackknife (Mohammad & Percival 2022); TreeCorr >= 5.1 only.
        return treecorr.NNCorrelation(cross_patch_weight='match', **kw)
    except (TypeError, ValueError):
        return treecorr.NNCorrelation(**kw)


def run_bin(df, box, mag_min, mag_max, out_dir, theta_min, theta_max, nbins,
            bin_slop, factor, nthreads, n_jk, seed):
    col = f'{MAG_COL}{MAG_OFFSET:+.2f}' if MAG_OFFSET else MAG_COL
    tag = f'{col}_{mag_min:.2f}-{mag_max:.2f}'
    m = (df[MAG_COL].values >= mag_min) & (df[MAG_COL].values < mag_max)
    data = df.loc[m]
    d_ra = np.array(data['ra_deg'].values, dtype=np.float64) % 360.0
    d_dec = np.array(data['dec_deg'].values, dtype=np.float64)

    print(f"[{tag}] {len(d_ra)} galaxies")
    if len(d_ra) < n_jk:
        print(f"[{tag}] too few galaxies for {n_jk} jackknife patches, skipping")
        return

    rng = np.random.default_rng(seed)
    r_ra, r_dec = sample_randoms_uniform(int(factor * len(d_ra)), box, rng)
    print(f"[{tag}] {len(r_ra)} randoms")

    # Jackknife patches: KMeans on the data, randoms use the same centres
    d_cat = treecorr.Catalog(ra=d_ra, dec=d_dec, ra_units='deg', dec_units='deg',
                             npatch=n_jk, rng=np.random.RandomState(seed))
    r_cat = treecorr.Catalog(ra=r_ra, dec=r_dec, ra_units='deg', dec_units='deg',
                             patch_centers=d_cat.patch_centers)

    dd = make_nn(theta_min, theta_max, nbins, bin_slop, nthreads)
    dr = make_nn(theta_min, theta_max, nbins, bin_slop, nthreads)
    rr = make_nn(theta_min, theta_max, nbins, bin_slop, nthreads)
    dd.process(d_cat)
    dr.process(d_cat, r_cat)
    rr.process(r_cat)

    # Landy-Szalay: (DD - 2DR + RR) / RR, with TreeCorr's pair normalisations
    w_full, _ = dd.calculateXi(rr=rr, dr=dr)
    cov = dd.cov                      # delete-one jackknife over the patches
    err = np.sqrt(np.diag(cov))

    # Per-patch delete-one realisations (same as the old w_jackknife array)
    try:
        w_jk, _ = dd.build_cov_design_matrix('jackknife')
    except AttributeError:            # TreeCorr < 4.3
        w_jk = np.full((n_jk, nbins), np.nan)

    theta_edges = dd.left_edges.tolist() + [dd.right_edges[-1]]
    theta_edges = np.asarray(theta_edges)
    # geometric bin centres (log-spaced bins); meanr = pair-weighted mean theta
    th = np.sqrt(theta_edges[:-1] * theta_edges[1:])

    np.savez(os.path.join(out_dir, f'w_theta_{tag}.npz'),
             theta_edges=theta_edges, theta_centers=th, theta_mean=dd.meanr,
             w=w_full, w_jackknife=w_jk, cov=cov, err=err,
             dd_npairs=dd.npairs, dr_npairs=dr.npairs, rr_npairs=rr.npairs,
             n_data=len(d_ra), n_random=len(r_ra),
             mag_min=mag_min, mag_max=mag_max)
    pd.DataFrame({'theta_deg': th, 'theta_mean_deg': dd.meanr,
                  'w': w_full, 'w_err_jk': err}).to_csv(
        os.path.join(out_dir, f'w_theta_{tag}.csv'), index=False)
    print(f"[{tag}] saved")


def load_data(path):
    cols = ['ra_deg', 'dec_deg', MAG_COL]
    df = pd.read_parquet(path, columns=cols)
    for c in cols:
        df[c] = df[c].astype(np.float64)
    df[MAG_COL] += MAG_OFFSET
    ok = np.isfinite(df[cols].values).all(axis=1)
    return df.loc[ok].reset_index(drop=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', default=PARQUET)
    p.add_argument('--outdir', default=str(DATA_DIR / 'magnet_w_theta'))
    p.add_argument('--thmin', type=float, default=0.01, help='deg')
    p.add_argument('--thmax', type=float, default=5.0, help='deg')
    p.add_argument('--nbins', type=int, default=15)
    p.add_argument('--bin-slop', type=float, default=0.0,
                   help='TreeCorr bin_slop; 0 = exact binning (slowest), '
                        'raise (e.g. 0.1-1) for speed')
    p.add_argument('--factor', type=int, default=10, help='randoms / data')
    p.add_argument('--nthreads', type=int, default=4)
    p.add_argument('--njk', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--mag-col', default=MAG_COL,
                   help='magnitude column to cut on (m_z = no dust)')
    p.add_argument('--mag-offset', type=float, default=MAG_OFFSET,
                   help='added to the magnitudes before cutting '
                        '(e.g. to test a zero-point shift)')
    a = p.parse_args()
    MAG_COL, MAG_OFFSET = a.mag_col, a.mag_offset

    os.makedirs(a.outdir, exist_ok=True)

    df = load_data(a.input)
    box = get_rectangle(df['ra_deg'].values, df['dec_deg'].values)
    print(f"Rectangle: RA {box['ra_ref'] + box['rel_min']:.3f} -> "
          f"{box['ra_ref'] + box['rel_max']:.3f} (mod 360), "
          f"Dec {box['dec_min']:.3f} -> {box['dec_max']:.3f}")

    for mag_min, mag_max in MAG_BINS:
        run_bin(df, box, mag_min, mag_max, a.outdir, a.thmin, a.thmax,
                a.nbins, a.bin_slop, a.factor, a.nthreads, a.njk, a.seed)
