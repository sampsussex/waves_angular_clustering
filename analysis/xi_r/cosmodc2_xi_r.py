"""
Real-space 3D correlation function xi(r) for the CosmoDC2 mock
(the CosmoDC2 counterpart of magneticum_xi_r.py).

 - Unlensed positions (ra_true, dec_true) and the cosmological redshift
   (redshift_true), so this is xi(r) with no redshift-space distortions.
 - Magnitude cut on the unlensed apparent magnitude mag_true_z_lsst, same
   samples as for Magneticum:
        m < 21.1,  18.5 < m < 19.5,  19.5 < m < 20.5
 - Footprint: galaxies cut to the box RA 50-73, Dec -44 to -26 deg; randoms
   uniform on the sphere inside it (see cosmodc2_common.Footprint); redshifts resampled from the
   data n(z) of each sample.
 - Landy-Szalay estimator with TreeCorr on 3D positions (comoving Mpc/h) and
   delete-one jackknife errors from sky patches, all in one pass. (The
   Magneticum script uses Corrfunc and recomputes the counts for each
   jackknife region; at ~17x the area that loop is too slow here.)

Output ($WAVES_DATA/cosmodc2_xi_r): xi_r_<tag>.npz / .csv with the same keys
as the Magneticum files.

Usage (on the cluster; not run locally):
    python cosmodc2_xi_r.py --nthreads 32
    python cosmodc2_xi_r.py --input /path/to/cosmodc2_zlt22p5.parquet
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

# (mag_min, mag_max); None = no limit on that side.  mag_min <= m < mag_max
SAMPLES = [
    (None, 21.1),
    (18.5, 19.5),
    (19.5, 20.5),
]


def run_sample(df, foot, centres, mag_col, mag_offset, mag_min, mag_max,
               out_dir, nn_args, factor, seed):
    tag = dc2.mag_tag(mag_col, mag_offset, mag_min, mag_max)
    data = df.loc[dc2.mag_mask(df[mag_col].values, mag_min, mag_max)]
    n_d = len(data)
    print(f'[{tag}] {n_d} galaxies', flush=True)
    if n_d < len(centres):
        print(f'[{tag}] too few galaxies for {len(centres)} patches, skipping')
        return

    d_ra, d_dec = data[dc2.RA_COL].values, data[dc2.DEC_COL].values
    d_z = data[dc2.Z_COL].values

    rng = np.random.default_rng(seed)
    n_r = int(factor * n_d)
    r_ra, r_dec = foot.randoms(n_r, rng)
    r_z = rng.choice(d_z, size=n_r, replace=True)        # data n(z)

    cosmo = dc2.get_cosmology()
    z_eff = dc2.compute_z_eff(d_z, cosmo)
    print(f'[{tag}] {n_r} randoms; z_eff = {z_eff:.4f}, '
          f'median z = {np.median(d_z):.4f}', flush=True)

    # Comoving distance via interpolation (exact enough, much faster)
    z_grid = np.linspace(0.0, max(d_z.max(), r_z.max()) * 1.001, 4000)
    dc_grid = cosmo.comoving_distance(z_grid).value
    d_cat = treecorr.Catalog(ra=d_ra, dec=d_dec, r=np.interp(d_z, z_grid, dc_grid),
                             ra_units='deg', dec_units='deg',
                             patch=dc2.assign_patches(d_ra, d_dec, centres))
    r_cat = treecorr.Catalog(ra=r_ra, dec=r_dec, r=np.interp(r_z, z_grid, dc_grid),
                             ra_units='deg', dec_units='deg',
                             patch=dc2.assign_patches(r_ra, r_dec, centres))

    xi, cov, xi_jk, dd, dr, rr = dc2.landy_szalay(d_cat, r_cat, nn_args)
    err = np.sqrt(np.diag(cov))
    r_edges = dc2.bin_edges(dd)
    r_centers = np.sqrt(r_edges[:-1] * r_edges[1:])

    np.savez(os.path.join(out_dir, f'xi_r_{tag}.npz'),
             r_edges=r_edges, r_centers=r_centers, r_mean=dd.meanr, xi=xi,
             xi_jackknife=xi_jk, cov=cov, err=err, z_eff=z_eff,
             dd_npairs=dd.npairs, dr_npairs=dr.npairs, rr_npairs=rr.npairs,
             n_data=n_d, n_random=n_r, area_deg2=foot.area_deg2,
             mag_min=np.nan if mag_min is None else mag_min,
             mag_max=np.nan if mag_max is None else mag_max)
    pd.DataFrame({'r_Mpc_h': r_centers, 'r_mean_Mpc_h': dd.meanr, 'xi': xi,
                  'xi_err_jk': err, 'z_eff': z_eff}).to_csv(
        os.path.join(out_dir, f'xi_r_{tag}.csv'), index=False)
    print(f'[{tag}] saved', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', default=dc2.PARQUET)
    p.add_argument('--outdir', default=str(DATA_DIR / 'cosmodc2_xi_r'))
    p.add_argument('--rmin', type=float, default=0.1, help='Mpc/h')
    p.add_argument('--rmax', type=float, default=50.0, help='Mpc/h')
    p.add_argument('--nbins', type=int, default=15)
    p.add_argument('--bin-slop', type=float, default=0.1,
                   help='TreeCorr bin_slop; 0 = exact binning (much slower '
                        'at this catalogue size)')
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
    df = dc2.load_data(a.input, a.mag_col, a.mag_offset, with_z=True)
    print(f'{len(df)} galaxies read from {a.input}')

    # Footprint and jackknife patches from the whole table, shared by all samples
    foot = dc2.Footprint()
    print(foot.describe())
    df = foot.cut(df)
    ra, dec = df[dc2.RA_COL].values, df[dc2.DEC_COL].values
    foot.check(ra, dec)
    centres = dc2.jackknife_centres(ra, dec, a.njk, a.seed)

    nn_args = dict(min_sep=a.rmin, max_sep=a.rmax, nbins=a.nbins,
                   bin_slop=a.bin_slop, nthreads=a.nthreads)
    for mag_min, mag_max in SAMPLES:
        run_sample(df, foot, centres, a.mag_col, a.mag_offset, mag_min, mag_max,
                   a.outdir, nn_args, a.factor, a.seed)
