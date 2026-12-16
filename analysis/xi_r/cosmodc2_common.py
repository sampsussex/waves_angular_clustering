"""
Shared pieces for the CosmoDC2 clustering scripts (cosmodc2_xi_r.py,
w_theta_cosmodc2.py).

Input: the Parquet table written by the GCRCatalogs extraction script
(cosmoDC2_v1.1.4_image, mag_z_lsst < 22.5). The scripts use the *unlensed*
quantities throughout:
    ra_true, dec_true     positions without lensing deflection
    redshift_true         cosmological redshift (no peculiar velocities)
    mag_true_z_lsst       apparent AB magnitude without lensing magnification

Footprint: a fixed RA/Dec box (RA_RANGE x DEC_RANGE) inside the regular
cosmoDC2 tiling. Galaxies outside it, including those scattered beyond the
regular footprint, are removed, and randoms are drawn uniformly on the sphere
inside it. Footprint.check() warns if any part of the box holds no galaxies,
i.e. if the box reaches past the tiling.

Jackknife regions: KMeans on the sky (TreeCorr) from a subsample of the data;
data and randoms are assigned to the nearest centre. The same sky regions are
used for w(theta) and xi(r), so xi(r) regions are columns through the full
redshift range rather than 3D blobs.

Dependencies: treecorr, astropy, pandas, pyarrow, numpy, scipy
"""
import numpy as np
import pandas as pd
import treecorr
from astropy.cosmology import FlatLambdaCDM
from scipy.stats import gaussian_kde

# --- EDIT: where the extracted table lives on the cluster --------------------
PARQUET = '/mnt/lustre/projects/astro/general/sp624/cosmodc2/cosmodc2_zlt22p5.parquet'

RA_COL, DEC_COL, Z_COL = 'ra_true', 'dec_true', 'redshift_true'
MAG_COL = 'mag_true_z_lsst'     # unlensed apparent AB; LSST z is close to VISTA Z

# Footprint: RA/Dec box (deg) kept for the analysis, lo <= x < hi.
RA_RANGE = (50.0, 73.0)
DEC_RANGE = (-44.0, -26.0)


# --------------------------------------------------------------------------
# Cosmology: Outer Rim (WMAP-7), Om0 = 0.2648, h = 0.71.
# H0 = 100 so distances come out in Mpc/h.
# --------------------------------------------------------------------------
def get_cosmology():
    return FlatLambdaCDM(H0=100.0, Om0=0.2648)


def to_cartesian(ra_deg, dec_deg, z, cosmo):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    d_c = cosmo.comoving_distance(z).value
    return (d_c * np.cos(dec) * np.cos(ra),
            d_c * np.cos(dec) * np.sin(ra),
            d_c * np.sin(dec))


def compute_z_eff(z_gal, cosmo, ngrid=2000, nmax=200_000, seed=0):
    """Effective redshift: int z N^2/(dV/dz) dz / int N^2/(dV/dz) dz.
    The KDE uses a random subsample of at most nmax galaxies."""
    z_gal = np.asarray(z_gal, dtype=np.float64)
    if len(z_gal) > nmax:
        z_gal = np.random.default_rng(seed).choice(z_gal, nmax, replace=False)
    z = np.linspace(z_gal.min(), z_gal.max(), ngrid)
    w = gaussian_kde(z_gal)(z) ** 2 / cosmo.differential_comoving_volume(z).value
    trapz = getattr(np, 'trapezoid', None) or np.trapz
    return float(trapz(z * w, z) / trapz(w, z))


def load_data(path, mag_col, mag_offset=0.0, with_z=True):
    """Read the needed columns as float64 and drop non-finite rows."""
    cols = [RA_COL, DEC_COL, mag_col] + ([Z_COL] if with_z else [])
    df = pd.read_parquet(path, columns=cols)
    for c in cols:
        df[c] = df[c].astype(np.float64)
    df[RA_COL] %= 360.0
    df[mag_col] += mag_offset
    ok = np.isfinite(df[cols].values).all(axis=1)
    if with_z:
        ok &= df[Z_COL].values > 0
    return df.loc[ok].reset_index(drop=True)


def mag_mask(mags, mag_min, mag_max):
    m = np.ones(len(mags), dtype=bool)
    if mag_min is not None:
        m &= mags >= mag_min
    if mag_max is not None:
        m &= mags < mag_max
    return m


def mag_tag(mag_col, mag_offset, mag_min, mag_max):
    lo = 'x' if mag_min is None else f'{mag_min:.2f}'
    hi = 'x' if mag_max is None else f'{mag_max:.2f}'
    col = f'{mag_col}{mag_offset:+.2f}' if mag_offset else mag_col
    return f'{col}_{lo}-{hi}'


# --------------------------------------------------------------------------
# Footprint and randoms
# --------------------------------------------------------------------------
class Footprint:
    """RA/Dec box; randoms uniform in RA and sin(dec), i.e. uniform on the sphere."""

    def __init__(self, ra_range=RA_RANGE, dec_range=DEC_RANGE):
        self.ra_min, self.ra_max = ra_range
        self.dec_min, self.dec_max = dec_range
        self.s_min = np.sin(np.radians(self.dec_min))
        self.s_max = np.sin(np.radians(self.dec_max))
        self.area_deg2 = (np.radians(self.ra_max - self.ra_min)
                          * (self.s_max - self.s_min) * (180.0 / np.pi) ** 2)

    def contains(self, ra, dec):
        return ((ra >= self.ra_min) & (ra < self.ra_max)
                & (dec >= self.dec_min) & (dec < self.dec_max))

    def cut(self, df):
        """Keep only galaxies inside the box."""
        k = self.contains(df[RA_COL].values, df[DEC_COL].values)
        print(f'footprint cut: kept {k.sum()} of {len(df)} galaxies '
              f'({100 * (1 - k.mean()):.2f}% outside the box)')
        return df.loc[k].reset_index(drop=True)

    def randoms(self, n, rng):
        ra = rng.uniform(self.ra_min, self.ra_max, n)
        dec = np.degrees(np.arcsin(rng.uniform(self.s_min, self.s_max, n)))
        return ra, dec

    def check(self, ra, dec, cell_deg=0.25):
        """Count galaxies in ~cell_deg cells of equal area across the box and
        warn about empty or sparse cells (the box reaching past the tiling)."""
        n_ra = max(1, int(round((self.ra_max - self.ra_min) / cell_deg)))
        n_s = max(1, int(round((self.dec_max - self.dec_min) / cell_deg)))
        h, _, _ = np.histogram2d(ra, np.sin(np.radians(dec)), bins=[n_ra, n_s],
                                 range=[[self.ra_min, self.ra_max],
                                        [self.s_min, self.s_max]])
        med = np.median(h)
        low = h < 0.5 * med
        print(f'footprint check: {h.size} cells, median {med:.0f} galaxies/cell, '
              f'{int((h == 0).sum())} empty, {int(low.sum())} below half the median')
        if low.any():
            i, j = np.nonzero(low)
            print('  WARNING: sparse cells near RA '
                  f'{np.unique(np.round(self.ra_min + (i + 0.5) * cell_deg, 1))[:10]}, '
                  f'Dec {np.unique(np.round(self.dec_min + (j + 0.5) * cell_deg, 1))[:10]}'
                  ' (approximate); shrink RA_RANGE/DEC_RANGE')

    def describe(self):
        return (f'footprint: RA {self.ra_min}-{self.ra_max}, '
                f'Dec {self.dec_min}-{self.dec_max} deg, {self.area_deg2:.1f} deg^2')


# --------------------------------------------------------------------------
# Jackknife regions on the sky
# --------------------------------------------------------------------------
def _unit_vec(ra, dec):
    ra_r, dec_r = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec_r) * np.cos(ra_r),
                            np.cos(dec_r) * np.sin(ra_r),
                            np.sin(dec_r)])


def jackknife_centres(ra, dec, n_jk, seed, nmax=1_000_000):
    """KMeans patch centres (unit vectors) from a subsample of the galaxies."""
    rng = np.random.default_rng(seed)
    if len(ra) > nmax:
        k = rng.choice(len(ra), nmax, replace=False)
        ra, dec = ra[k], dec[k]
    cat = treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg',
                           npatch=n_jk, rng=np.random.RandomState(seed))
    c = np.asarray(cat.patch_centers, dtype=np.float64)
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def assign_patches(ra, dec, centres, chunk=5_000_000):
    """Label each point with its nearest centre (largest dot product)."""
    lab = np.empty(len(ra), dtype=np.int32)
    for i in range(0, len(ra), chunk):
        v = _unit_vec(ra[i:i + chunk], dec[i:i + chunk])
        lab[i:i + chunk] = np.argmax(v @ centres.T, axis=1)
    return lab


def make_nn(min_sep, max_sep, nbins, bin_slop, nthreads, sep_units=None):
    """Log-spaced bins, jackknife variance from patches. sep_units='deg' for
    w(theta); None for 3D catalogues (separations in the units of r, Mpc/h)."""
    kw = dict(min_sep=min_sep, max_sep=max_sep, nbins=nbins, bin_type='Log',
              bin_slop=bin_slop, var_method='jackknife', num_threads=nthreads)
    if sep_units:
        kw['sep_units'] = sep_units
    try:
        # 'match' weighting of cross-patch pairs (Mohammad & Percival 2022);
        # TreeCorr >= 5.1 only.
        return treecorr.NNCorrelation(cross_patch_weight='match', **kw)
    except (TypeError, ValueError):
        return treecorr.NNCorrelation(**kw)


def landy_szalay(d_cat, r_cat, nn_args):
    """Run DD, DR, RR and return (xi, cov, xi_jk, dd, dr, rr)."""
    dd, dr, rr = (make_nn(**nn_args) for _ in range(3))
    dd.process(d_cat)
    dr.process(d_cat, r_cat)
    rr.process(r_cat)
    xi, _ = dd.calculateXi(rr=rr, dr=dr)
    cov = dd.cov
    try:
        xi_jk, _ = dd.build_cov_design_matrix('jackknife')
    except AttributeError:            # TreeCorr < 4.3
        xi_jk = np.full((d_cat.npatch, len(xi)), np.nan)
    return xi, cov, xi_jk, dd, dr, rr


def bin_edges(nn):
    return np.asarray(nn.left_edges.tolist() + [nn.right_edges[-1]])
