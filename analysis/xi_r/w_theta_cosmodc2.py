"""
Angular correlation function w(theta) for the CosmoDC2 mock
(the CosmoDC2 counterpart of w_theta_magneticum.py).

 - Unlensed positions (ra_true, dec_true).
 - Magnitude bins on the unlensed apparent magnitude mag_true_z_lsst, same
   bins as for Magneticum:
        16 < m < 17.5,  17.5 < m < 18.5,  18.5 < m < 19.5,
        19.5 < m < 20.5, 20.5 < m < 21.25, 21.25 < m < 22
 - Footprint: galaxies cut to the box RA 50-73, Dec -44 to -26 deg; randoms
   uniform on the sphere inside it (see cosmodc2_common.Footprint).
 - Landy-Szalay estimator (TreeCorr) + delete-one jackknife errors from KMeans
   sky patches built once from the whole catalogue.

Output ($WAVES_DATA/cosmodc2_w_theta): w_theta_<tag>.npz / .csv with the same
keys as the Magneticum files.

Usage (on the cluster; not run locally):
    python w_theta_cosmodc2.py --nthreads 32
    python w_theta_cosmodc2.py --input /path/to/cosmodc2_zlt22p5.parquet
"""
import os
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import treecorr

sys.path.insert(0, str(Path(globals().get('__file__', Path.cwd() / '_'))
                       .resolve().parents[1]))
sys.path.insert(0, str(Path(globals().get('__file__', Path.cwd() / '_'))
                       .resolve().parent))
from common.paths import DATA_DIR  # noqa: E402
import cosmodc2_common as dc2      # noqa: E402

MAG_BINS = [
    (16.0, 17.5),
    (17.5, 18.5),
    (18.5, 19.5),
    (19.5, 20.5),
    (20.5, 21.25),
    (21.25, 22.0),
]


def run_bin(df, foot, centres, mag_col, mag_offset, mag_min, mag_max,
            out_dir, nn_args, factor, seed):
    tag = dc2.mag_tag(mag_col, mag_offset, mag_min, mag_max)
    data = df.loc[dc2.mag_mask(df[mag_col].values, mag_min, mag_max)]
    d_ra, d_dec = data[dc2.RA_COL].values, data[dc2.DEC_COL].values
    n_d = len(d_ra)
    print(f'[{tag}] {n_d} galaxies', flush=True)
    if n_d < len(centres):
        print(f'[{tag}] too few galaxies for {len(centres)} patches, skipping')
        return

    rng = np.random.default_rng(seed)
    n_r = int(factor * n_d)
    r_ra, r_dec = foot.randoms(n_r, rng)
    print(f'[{tag}] {n_r} randoms', flush=True)

    d_cat = treecorr.Catalog(ra=d_ra, dec=d_dec, ra_units='deg', dec_units='deg',
                             patch=dc2.assign_patches(d_ra, d_dec, centres))
    r_cat = treecorr.Catalog(ra=r_ra, dec=r_dec, ra_units='deg', dec_units='deg',
                             patch=dc2.assign_patches(r_ra, r_dec, centres))

    w, cov, w_jk, dd, dr, rr = dc2.landy_szalay(d_cat, r_cat, nn_args)
    err = np.sqrt(np.diag(cov))
    theta_edges = dc2.bin_edges(dd)
    th = np.sqrt(theta_edges[:-1] * theta_edges[1:])

    np.savez(os.path.join(out_dir, f'w_theta_{tag}.npz'),
             theta_edges=theta_edges, theta_centers=th, theta_mean=dd.meanr,
             w=w, w_jackknife=w_jk, cov=cov, err=err,
             dd_npairs=dd.npairs, dr_npairs=dr.npairs, rr_npairs=rr.npairs,
             n_data=n_d, n_random=n_r, area_deg2=foot.area_deg2,
             mag_min=mag_min, mag_max=mag_max)
    pd.DataFrame({'theta_deg': th, 'theta_mean_deg': dd.meanr,
                  'w': w, 'w_err_jk': err}).to_csv(
        os.path.join(out_dir, f'w_theta_{tag}.csv'), index=False)
    print(f'[{tag}] saved', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', default=dc2.PARQUET)
    p.add_argument('--outdir', default=str(DATA_DIR / 'cosmodc2_w_theta'))
    p.add_argument('--thmin', type=float, default=0.01, help='deg')
    p.add_argument('--thmax', type=float, default=5.0, help='deg')
    p.add_argument('--nbins', type=int, default=15)
    p.add_argument('--bin-slop', type=float, default=0.0,
                   help='TreeCorr bin_slop; 0 = exact binning (slowest), '
                        'raise (e.g. 0.1-1) for speed')
    p.add_argument('--factor', type=float, default=10, help='randoms / data')
    p.add_argument('--nthreads', type=int, default=4)
    p.add_argument('--njk', type=int, default=50,
                   help='jackknife patches (~9 deg^2 each for 50)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--mag-col', default=dc2.MAG_COL,
                   help='magnitude column to cut on, e.g. mag_true_z_sdss')
    p.add_argument('--mag-offset', type=float, default=0.0,
                   help='added to the magnitudes before cutting (tests only)')
    a = p.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    df = dc2.load_data(a.input, a.mag_col, a.mag_offset, with_z=False)
    print(f'{len(df)} galaxies read from {a.input}')

    foot = dc2.Footprint()
    print(foot.describe())
    df = foot.cut(df)
    ra, dec = df[dc2.RA_COL].values, df[dc2.DEC_COL].values
    foot.check(ra, dec)
    centres = dc2.jackknife_centres(ra, dec, a.njk, a.seed)

    nn_args = dict(min_sep=a.thmin, max_sep=a.thmax, nbins=a.nbins,
                   bin_slop=a.bin_slop, nthreads=a.nthreads, sep_units='deg')
    for mag_min, mag_max in MAG_BINS:
        run_bin(df, foot, centres, a.mag_col, a.mag_offset, mag_min, mag_max,
                a.outdir, nn_args, a.factor, a.seed)
