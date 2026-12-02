"""Magneticum: compare the measured xi(r) with the measured w(theta) through
the Limber equation, in the style of limber_scaling_tests.py.

Inputs (written by magneticum_xi_r.py and w_theta_magneticum.py), under
$WAVES_DATA/magneticum (default <repo>/data/magneticum):
    xi_output/xi_r_<tag>.npz          real-space xi(r), z_true
    wtheta_output/w_theta_<tag>.npz   w(theta) per magnitude slice

Two tests
---------
1. Forward: fit a continuous double power law to the measured xi(r) of a
   reference sample, Limber-project it with each slice's n(z) and compare with
   the measured w(theta). The band is the jackknife spread of the prediction
   (xi(r) refitted on each jackknife realisation).
       w(theta) = int dz p(z)^2 (dz/dx) F(z) wp(x theta)
       F(z)     = [(1+z)/(1+z_eff)]^(-eta)         (eta = 0 by default)
2. Inverse: infer xi(r) from each w(theta) slice the same way
   limber_scaling_tests.fit_xi_from_reference does (hinge fixed in angle,
   theta_break -> r_b = theta_break D_ref) and overlay the measured xi(r)
   of the sample with the same magnitude cut.

n(z)
----
The true n(z) of each slice comes from nz_magneticum.npz, made on the
machine that holds the catalogue with
    python compare_magneticum.py --make-nz [--parquet PATH]
which histograms z_true per slice and also measures the fraction of the
w(theta) random rectangle the galaxies actually occupy. Without that file the
AASDH GAMA LF n(z) (K = 0) is used as a stand-in and a warning is printed.

Footprint check
---------------
If the randoms cover more sky than the galaxies, LS gives roughly
    w_meas ~ (1 + w) / f - 1
so w(theta) plateaus at 1/f - 1 instead of tending to 0. With
--footprint auto (default) a plateau above 0.3 at theta > 1 deg triggers
    w = (1 + w_meas) f - 1,  sigma = f sigma_meas
with f from nz_magneticum.npz (f_w) or, failing that, from the plateau.
This is a diagnostic only: the jackknife errors are then dominated by the
footprint and the real fix is to rerun w(theta) with matching randoms.

Outputs (plot_dir, default <repo>/plots/xi_r/magneticum)
    nz.pdf, xi_measured.pdf, w_limber_<ref>.pdf, xi_from_w.pdf,
    magneticum_tables.tex, magneticum_results.pkl
Re-draw from the pickle without refitting:
    python compare_magneticum.py --redraw plot_dir/magneticum_results.pkl

Units: r in Mpc/h (H0 = 100), theta in deg. Errors are diagonal (jackknife).
"""
import os
import re
import glob
import math
import shutil
import pickle
import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.optimize import least_squares
from scipy.special import (beta as _beta, betainc as _betainc,
                           gamma as _gamma, gammaincc, exp1)

_trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
DATA_DIR = os.environ.get('WAVES_DATA', os.path.join(REPO_DIR, 'data'))
XI_DIR = os.path.join(DATA_DIR, 'magneticum', 'xi_output')
W_DIR = os.path.join(DATA_DIR, 'magneticum', 'wtheta_output')
NZ_FILE = os.path.join(DATA_DIR, 'magneticum', 'nz_magneticum.npz')
PLOT_DIR = os.path.join(REPO_DIR, 'plots', 'xi_r', 'magneticum')
PARQUET = '/mnt/lustre/projects/astro/general/sp624/magneticum/galaxies.parquet'
MAG_COL, Z_COL = 'm_z', 'z_true'
OM0 = 0.272                        # Magneticum WMAP7

# ---------------------------------------------------------------------------
# Style (as limber_scaling_tests.py)
# ---------------------------------------------------------------------------
style1 = {
    'lines.linewidth': 3, 'lines.antialiased': True,
    'text.usetex': True, 'font.size': 16.0, 'font.family': 'serif',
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
COL_W = 240 / 72.27     # MNRAS single column
PAGE_W = 504 / 72.27    # MNRAS full page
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


def use_mnras_style(use_tex=True):
    if use_tex and shutil.which('latex') is None:
        print('latex not found on PATH -> falling back to mathtext')
        use_tex = False
    plt.rcParams.update(style1)
    plt.rcParams.update(mnras)
    plt.rcParams.update({'text.usetex': use_tex, 'mathtext.fontset': 'cm',
                         'font.serif': ['Computer Modern Roman',
                                        'DejaVu Serif']})
    return use_tex


_MAG_RE = re.compile(r'([-\d.]+)\s*<\s*([A-Za-z]+)\s*<\s*([-\d.]+)')


def mag_label(label):
    """'16<Z<17.5' -> '$16 < Z < 17.5$'; 'Z<21.1' -> '$Z < 21.1$'."""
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
    return sorted(set(labels), key=lambda l: (_mag_lo(l), str(l)))


def slice_colours(labels, cmap='inferno', lo=0.1, hi=0.8):
    labels = sort_labels(labels)
    cm = plt.get_cmap(cmap)
    xs = np.linspace(lo, hi, max(len(labels), 1))
    return {l: cm(x) for l, x in zip(labels, xs)}


def draw_band(ax, x, lo, hi, colour, alpha=0.3, **kw):
    ax.fill_between(x, lo, hi, color=colour, alpha=alpha, lw=0, **kw)


def _no_grid(*axes):
    for a in axes:
        if a is not None:
            a.grid(False)


def _strip_ylim(*arrays, floor=0.15, cap=1.0):
    v = np.concatenate([np.abs(np.ravel(a)) for a in arrays if np.size(a)]
                       or [np.zeros(1)])
    v = v[np.isfinite(v)]
    m = 1.2 * v.max() if v.size else floor
    m = min(max(m, floor), cap)
    return -m, m


# ---------------------------------------------------------------------------
# Cosmology, xi(r) model, Limber kernel (as limber_scaling_tests.py)
# ---------------------------------------------------------------------------
class FlatLCDM:
    """Flat LCDM with H0 = 100: distances in Mpc/h."""

    C_KMS = 299792.458

    def __init__(self, Om0=OM0, zmax=10.0, n=20001):
        self.Om0 = Om0
        zg = np.linspace(0.0, zmax, n)
        f = self.dxdz(zg)
        self._zg = zg
        self._dc = np.concatenate([[0.0], np.cumsum(
            0.5 * (f[1:] + f[:-1]) * np.diff(zg))])

    def dxdz(self, z):
        z = np.asarray(z, float)
        return self.C_KMS / (100.0 * np.sqrt(self.Om0 * (1 + z) ** 3
                                             + 1 - self.Om0))

    def dc(self, z):
        return np.interp(z, self._zg, self._dc)

    def distmod(self, z):
        dl = (1 + np.asarray(z, float)) * self.dc(z)
        return 5 * np.log10(np.maximum(dl, 1e-30)) + 25

    def dVdz_deg2(self, z):
        return self.dxdz(z) * self.dc(z) ** 2 * (math.pi / 180) ** 2


def xi_dpl(r, p):
    """Continuous double power law; p = (ln xi(r_b), gamma1, gamma2, ln r_b)."""
    ln_xib, g1, g2, ln_rb = p
    lr = np.log(np.asarray(r, float)) - ln_rb
    return np.exp(ln_xib - np.where(lr < 0, g1, g2) * lr)


def wp_dpl(rp, p):
    """Exact wp(rp) = 2 int_0^inf xi(sqrt(rp^2 + u^2)) du (gamma_1,2 > 1)."""
    ln_xib, g1, g2, ln_rb = p
    rb = math.exp(ln_rb)
    rp = np.asarray(rp, float)
    xib = math.exp(ln_xib)
    a1, a2 = 0.5 * (g1 - 1), 0.5 * (g2 - 1)
    tb = np.minimum((rp / rb) ** 2, 1.0)
    outer = xib * rb ** g2 * rp ** (1 - g2) * _beta(a2, 0.5)
    inner = xib * rb ** g1 * rp ** (1 - g1) * _beta(a1, 0.5)
    return outer * _betainc(a2, 0.5, tb) + inner * (1 - _betainc(a1, 0.5, tb))


class LimberKernel:
    """weight(z) = p(z)^2 (dz/dx) F(z); w(theta) = int dz weight wp(x theta)."""

    def __init__(self, z, x, dzdx, p, eta=0.0, z_ref=0.0):
        self.z, self.x = z, x
        F = ((1.0 + z) / (1.0 + z_ref)) ** (-eta)
        self.weight = np.asarray(p, float) ** 2 * dzdx * F

    def w_theta(self, theta_deg, p):
        rp = np.radians(np.atleast_1d(theta_deg))[:, None] * self.x[None, :]
        return _trapz(self.weight[None, :] * wp_dpl(rp, p), self.z, axis=1)

    def characteristic_depth(self, gamma):
        m = (_trapz(self.weight * self.x ** (1 - gamma), self.z)
             / _trapz(self.weight, self.z))
        return m ** (1.0 / (1.0 - gamma))

    def x_quantile(self, q):
        c = np.concatenate([[0.0], np.cumsum(
            0.5 * (self.weight[1:] + self.weight[:-1]) * np.diff(self.z))])
        return float(np.interp(q * c[-1], c, self.x))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def make_label(lo, hi, fallback):
    if np.isfinite(lo) and np.isfinite(hi):
        return f'{lo:g}<Z<{hi:g}'
    if np.isfinite(hi):
        return f'Z<{hi:g}'
    if np.isfinite(lo):
        return f'Z>{lo:g}'
    return fallback


def _load(path, prefix, xkey, ykey, jkkey):
    d = np.load(path)
    lo, hi = float(d['mag_min']), float(d['mag_max'])
    tag = os.path.basename(path)[len(prefix):-4]
    return dict(label=make_label(lo, hi, tag), file=os.path.basename(path),
                lo=lo, hi=hi, x=np.asarray(d[xkey], float),
                y=np.asarray(d[ykey], float), err=np.asarray(d['err'], float),
                jk=np.asarray(d[jkkey], float), n=int(d['n_data']),
                z_eff=float(d['z_eff']) if 'z_eff' in d.files else np.nan)


def load_xi(xi_dir):
    files = sorted(glob.glob(os.path.join(xi_dir, 'xi_r_*.npz')))
    return [_load(f, 'xi_r_', 'r_centers', 'xi', 'xi_jackknife')
            for f in files]


def load_w(w_dir):
    files = sorted(glob.glob(os.path.join(w_dir, 'w_theta_*.npz')))
    out = [_load(f, 'w_theta_', 'theta_centers', 'w', 'w_jackknife')
           for f in files]
    return sorted(out, key=lambda s: s['lo'])


# ---------------------------------------------------------------------------
# n(z) and footprint (from the catalogue)
# ---------------------------------------------------------------------------
def _rectangle(ra, dec):
    r = np.radians(ra)
    ra_ref = np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360
    ra_rel = ((ra - ra_ref + 180.0) % 360.0) - 180.0
    return ra_rel, dict(rel_min=ra_rel.min(), rel_max=ra_rel.max(),
                        s_min=np.sin(np.radians(dec.min())),
                        s_max=np.sin(np.radians(dec.max())))


def footprint_fraction(ra, dec, n_grid=100):
    """Fraction of the min/max RA-Dec rectangle (equal-area cells in
    RA x sin Dec) that contains at least one object."""
    ra_rel, b = _rectangle(np.asarray(ra, float), np.asarray(dec, float))
    s = np.sin(np.radians(dec))
    H, _, _ = np.histogram2d(ra_rel, s, bins=n_grid,
                             range=[[b['rel_min'], b['rel_max']],
                                    [b['s_min'], b['s_max']]])
    return float(np.mean(H > 0))


def make_nz_file(parquet, out, selections, zmax=3.0, nbins=600):
    """Histogram z_true per (label, lo, hi) and measure footprint fractions.
    f_w : rectangle of all finite rows (as w_theta_magneticum.py)
    f_xi: rectangle of rows with z > 0 (as magneticum_xi_r.py)"""
    import pandas as pd
    cols = ['ra_deg', 'dec_deg', Z_COL, MAG_COL]
    df = pd.read_parquet(parquet, columns=cols)
    v = df[cols].to_numpy(np.float64)
    v = v[np.isfinite(v).all(axis=1)]
    ra, dec, z, m = v.T
    good = z > 0
    edges = np.linspace(0.0, zmax, nbins + 1)
    labels, counts = [], []
    for label, lo, hi in selections:
        s = good.copy()
        if np.isfinite(lo):
            s &= m >= lo
        if np.isfinite(hi):
            s &= m < hi
        labels.append(label)
        counts.append(np.histogram(z[s], edges)[0])
        print(f'  n(z) {label}: {s.sum()} galaxies')
    f_w = footprint_fraction(ra, dec)
    f_xi = footprint_fraction(ra[good], dec[good])
    print(f'  rows with z <= 0: {(~good).sum()}; footprint fraction of the '
          f'rectangle: w(theta) box {f_w:.3f}, xi(r) box {f_xi:.3f}')
    np.savez(out, z_edges=edges, labels=np.array(labels),
             counts=np.array(counts), f_w=f_w, f_xi=f_xi)
    print('wrote', out)
    return out


# LF fallback (AASDH GAMA-III VISTA Z, H0 = 100, K = 0)
_LF = dict(Mstar=-21.814943193345457, alpha=-1.3166859304357672,
           P=1.625, Q=-0.07874999999999996, Mmin=-24.25, Mmax=-13.5)


def _upper_gamma(s, x):
    if s > 0:
        return _gamma(s) * gammaincc(s, x)
    if s == 0:
        return exp1(x)
    return (_upper_gamma(s + 1, x) - x ** s * np.exp(-x)) / s


def lf_dndz(z, lo, hi, cosmo):
    dm, dV = cosmo.distmod(z), cosmo.dVdz_deg2(z)

    def n(mag):
        M = np.clip(mag - dm, _LF['Mmin'], _LF['Mmax'])
        ms = _LF['Mstar'] - _LF['Q'] * z
        return 10 ** (0.4 * _LF['P'] * z) * _upper_gamma(
            _LF['alpha'] + 1, 10 ** (0.4 * (ms - M)))
    lo = lo if np.isfinite(lo) else 5.0
    return np.clip(n(hi) - n(lo), 0, None) * dV


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------
_XI_LO = np.array([-20.0, 1.05, 1.05, math.log(0.2)])
_XI_HI = np.array([10.0, 4.0, 6.0, math.log(30.0)])


def _cov_from_jac(sol):
    return np.linalg.pinv(sol.jac.T @ sol.jac)


def fit_xi_direct(r, xi, err, r_min, r_max, p0=None):
    """Double power law (r_b free) fitted to log xi with diagonal errors."""
    keep = (np.isfinite(xi) & np.isfinite(err) & (err > 0) & (xi > 0)
            & (r >= r_min) & (r <= r_max))
    rk, y, sy = r[keep], np.log(xi[keep]), err[keep] / xi[keep]
    if p0 is None:
        p0 = np.array([np.interp(math.log(2.0), np.log(rk), y), 1.8, 2.5,
                       math.log(2.0)])
    p0 = np.clip(p0, _XI_LO + 1e-6, _XI_HI - 1e-6)
    sol = least_squares(lambda p: (np.log(xi_dpl(rk, p)) - y) / sy, p0,
                        bounds=(_XI_LO, _XI_HI))
    return dict(params=sol.x, cov=_cov_from_jac(sol),
                chi2=float(np.sum(sol.fun ** 2)), dof=int(keep.sum()) - 4,
                r_range=(float(rk.min()), float(rk.max())))


def fit_xi_from_w(K, th, w, sig, theta_break_deg=1.1, gamma_scale=1.7):
    """xi(r) from w(theta), hinge fixed in angle (fit_xi_from_reference)."""
    ln_rb = math.log(math.radians(theta_break_deg)
                     * K.characteristic_depth(gamma_scale))
    model = lambda q: K.w_theta(th, (q[0], q[1], q[2], ln_rb))
    g0 = 1.8
    unit = model((0.0, g0, g0))
    pos = w > 0
    q0 = np.array([np.median(np.log(w[pos]) - np.log(unit[pos])), g0, g0])
    lo, hi = _XI_LO[:3], _XI_HI[:3]
    q0 = np.clip(q0, lo + 1e-6, hi - 1e-6)
    sol = least_squares(lambda q: (model(q) - w) / sig, q0, bounds=(lo, hi))
    return dict(params=np.append(sol.x, ln_rb), cov3=_cov_from_jac(sol),
                chi2=float(np.sum(sol.fun ** 2)), dof=len(th) - 3)


def _jk_sigma(X):
    """Jackknife standard deviation over the rows of X."""
    n = X.shape[0]
    return np.sqrt((n - 1) / n * np.sum((X - X.mean(0)) ** 2, axis=0))


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
class MagneticumLimberComparison:
    def __init__(self, xi_dir=XI_DIR, w_dir=W_DIR, nz_file=NZ_FILE,
                 ref_xi='18.5<Z<19.5', ref_w='18.5<Z<19.5', eta=0.0,
                 r_fit=(0.1, 20.0), theta_range=(None, None),
                 theta_break_deg=1.1, gamma_scale=1.7, footprint='auto',
                 zmax=3.0, n_z=600, n_mc=400, seed=42, verbose=True):
        self.verbose = verbose
        self.cosmo = FlatLCDM()
        self.z = np.linspace(1e-3, zmax, n_z)
        self.x = self.cosmo.dc(self.z)
        self.dzdx = 1.0 / self.cosmo.dxdz(self.z)
        self.xis = load_xi(xi_dir)
        self.ws = load_w(w_dir)
        if not self.xis or not self.ws:
            raise FileNotFoundError(f'No xi(r) in {xi_dir} or no w(theta) '
                                    f'in {w_dir}.')
        self.xi_by = {s['label']: s for s in self.xis}
        self.w_by = {s['label']: s for s in self.ws}
        for name, lab, by in (('ref_xi', ref_xi, self.xi_by),
                              ('ref_w', ref_w, self.w_by)):
            if lab not in by:
                raise ValueError(f'{name} {lab!r} not in {sorted(by)}')
        self.ref_xi, self.ref_w, self.eta = ref_xi, ref_w, float(eta)
        self.r_fit, self.theta_range = r_fit, theta_range
        self.theta_break_deg, self.gamma_scale = theta_break_deg, gamma_scale
        self.n_mc, self.rng = n_mc, np.random.default_rng(seed)
        self.products = {}
        self._load_nz(nz_file)
        self._footprint(footprint)

    def log(self, *a):
        if self.verbose:
            print(*a)

    # -------------------------- n(z) ---------------------------------
    def _load_nz(self, nz_file):
        self.p, self.nz_source, self.f_file = {}, None, None
        if nz_file and os.path.exists(nz_file):
            d = np.load(nz_file)
            zc = 0.5 * (d['z_edges'][1:] + d['z_edges'][:-1])
            tab = dict(zip([str(l) for l in d['labels']], d['counts']))
            self.f_file = float(d['f_w']) if 'f_w' in d.files else None
            self.nz_source = f'Magneticum z_true ({os.path.basename(nz_file)})'
        else:
            tab = None
            self.nz_source = 'AASDH GAMA LF (K = 0) stand-in'
            print(f'WARNING: {nz_file} not found -> using the {self.nz_source}'
                  f' n(z). Run --make-nz where the catalogue lives for the '
                  f'true mock n(z).')
        for s in self.ws + self.xis:
            lab = s['label']
            if tab is not None and lab in tab:
                p = np.interp(self.z, zc, tab[lab].astype(float), 0, 0)
            elif tab is not None:
                print(f'  WARNING: no n(z) for {lab} in {nz_file}; using LF')
                p = lf_dndz(self.z, s['lo'], s['hi'], self.cosmo)
            else:
                p = lf_dndz(self.z, s['lo'], s['hi'], self.cosmo)
            self.p[lab] = p / _trapz(p, self.z)

    def zmed(self, label):
        p = self.p[label]
        c = np.concatenate([[0], np.cumsum(0.5 * (p[1:] + p[:-1])
                                           * np.diff(self.z))])
        return float(np.interp(0.5 * c[-1], c, self.z))

    def z_ref(self, xi_label):
        ze = self.xi_by[xi_label]['z_eff']
        return ze if np.isfinite(ze) else self.zmed(xi_label)

    def kernel(self, w_label, z_ref):
        return LimberKernel(self.z, self.x, self.dzdx, self.p[w_label],
                            self.eta, z_ref)

    # ----------------------- footprint check -------------------------
    def _footprint(self, mode):
        plateau = np.array([np.median(s['y'][s['x'] >= 1.0]) for s in self.ws])
        self.w_plateau = plateau
        bad = np.median(plateau) > 0.3
        self.f_applied = None
        if mode == 'off' or (mode == 'auto' and not bad):
            if bad:
                print('WARNING: w(theta) plateaus at', np.round(plateau, 2),
                      'for theta > 1 deg (footprint correction is off).')
            return
        f = self.f_file if self.f_file else 1.0 / (1.0 + np.median(plateau))
        src = 'catalogue occupancy' if self.f_file else 'w(theta) plateau'
        print(f'WARNING: w(theta) plateaus at {np.median(plateau):.2f} for '
              f'theta > 1 deg: the randoms cover more sky than the galaxies.\n'
              f'  Rescaling w -> (1 + w) f - 1 with f = {f:.3f} ({src}). '
              f'Diagnostic only - rerun w(theta) with matching randoms.')
        for s in self.ws:
            s['y_raw'] = s['y']
            s['y'] = (1 + s['y']) * f - 1
            s['jk'] = (1 + s['jk']) * f - 1
            s['err'] = s['err'] * f
        self.f_applied = (float(f), src)

    def _theta_keep(self, th):
        lo, hi = self.theta_range
        k = np.ones_like(th, bool)
        if lo is not None:
            k &= th >= lo
        if hi is not None:
            k &= th <= hi
        return k

    # -------------------------- products -----------------------------
    def products_nz(self):
        slices = [dict(label=s['label'], p=self.p[s['label']],
                       zmed=self.zmed(s['label'])) for s in self.ws]
        zeff = {s['label']: self.z_ref(s['label']) for s in self.xis}
        self.products['nz'] = dict(kind='nz', z=self.z, slices=slices,
                                   xi_zeff=zeff, source=self.nz_source)
        return self.products['nz']

    def products_xi_measured(self):
        """Direct fits to every xi(r) sample, plus jackknife refits."""
        out = []
        for s in self.xis:
            f = fit_xi_direct(s['x'], s['y'], s['err'], *self.r_fit)
            jk = []
            for row in s['jk']:
                try:
                    jk.append(fit_xi_direct(s['x'], row, s['err'], *self.r_fit,
                                            p0=f['params'])['params'])
                except ValueError:
                    pass
            f['jk_params'] = np.array(jk)
            f['err_params'] = _jk_sigma(f['jk_params'])
            out.append(dict(label=s['label'], r=s['x'], xi=s['y'],
                            err=s['err'], z_eff=self.z_ref(s['label']),
                            n=s['n'], fit=f))
            p, e = f['params'], f['err_params']
            self.log(f"xi(r) {s['label']:>14s} [N={s['n']}, z_eff="
                     f"{self.z_ref(s['label']):.3f}]: gamma1 = {p[1]:.2f} +- "
                     f"{e[1]:.2f}, gamma2 = {p[2]:.2f} +- {e[2]:.2f}, "
                     f"r_b = {math.exp(p[3]):.2f} Mpc/h, xi(r_b) = "
                     f"{math.exp(p[0]):.3f}, chi2/dof = {f['chi2']:.1f}/"
                     f"{f['dof']}")
        self.fits = {d['label']: d['fit'] for d in out}
        r = np.logspace(np.log10(min(s['x'].min() for s in self.xis)),
                        np.log10(max(s['x'].max() for s in self.xis)), 200)
        self.products['xi_measured'] = dict(kind='xi_measured', samples=out,
                                            ref=self.ref_xi, r_grid=r,
                                            r_fit=self.r_fit)
        return self.products['xi_measured']

    def products_forward(self):
        """Limber prediction of every w(theta) slice from the reference xi(r)
        (and from the slice's own xi(r) where one was measured)."""
        if not hasattr(self, 'fits'):
            self.products_xi_measured()
        fref = self.fits[self.ref_xi]
        zr = self.z_ref(self.ref_xi)
        tg = np.logspace(np.log10(min(s['x'].min() for s in self.ws)) - 0.1,
                         np.log10(max(s['x'].max() for s in self.ws)) + 0.1,
                         120)
        slices = []
        for s in self.ws:
            lab = s['label']
            K = self.kernel(lab, zr)
            th, w, sig = s['x'], s['y'], s['err']
            pred = K.w_theta(th, fref['params'])
            jk_pred = np.array([K.w_theta(th, q) for q in fref['jk_params']])
            jk_grid = np.array([K.w_theta(tg, q) for q in fref['jk_params']])
            sig_pred = _jk_sigma(jk_pred)
            model = K.w_theta(tg, fref['params'])
            sig_grid = _jk_sigma(jk_grid)
            keep = self._theta_keep(th) & np.isfinite(w) & (sig > 0)
            chi2 = float(np.sum((w - pred)[keep] ** 2
                                / (sig ** 2 + sig_pred ** 2)[keep]))
            own = None
            if lab in self.fits and lab != self.ref_xi:
                Ko = self.kernel(lab, self.z_ref(lab))
                own = dict(model=Ko.w_theta(tg, self.fits[lab]['params']),
                           pred=Ko.w_theta(th, self.fits[lab]['params']))
            pos = w > 0
            slices.append(dict(
                label=lab, theta=th, w=w, sig=sig, pred=pred,
                sig_pred=sig_pred, theta_grid=tg, w_model=model,
                w_model_sig=sig_grid, own=own, chi2=chi2,
                n_points=int(keep.sum()), zmed=self.zmed(lab),
                resid=np.where(pos, np.log10(np.where(pos, w, 1) / pred),
                               np.nan),
                resid_err=np.where(pos, sig / (np.where(pos, w, 1)
                                               * math.log(10)), np.nan)))
            self.log(f'forward {lab:>14s}: chi2 = {chi2:.1f} / '
                     f'{keep.sum()} pts (xi from {self.ref_xi})'
                     + ('' if own is None else ', own xi(r) also shown'))
        name = f'w_limber_{_tag(self.ref_xi)}'
        self.products[name] = dict(kind='w_limber', ref_xi=self.ref_xi,
                                   eta=self.eta, z_ref=zr, slices=slices,
                                   footprint=self.f_applied,
                                   nz_source=self.nz_source)
        return self.products[name]

    def products_inverse(self, labels=None):
        """xi(r) inferred from each w(theta) slice; compared with the measured
        xi(r) of the same cut (or of ref_xi when there is none)."""
        if not hasattr(self, 'fits'):
            self.products_xi_measured()
        if labels is None:
            labels = [s['label'] for s in self.ws if s['label'] in self.fits]
            if self.ref_w not in labels:
                labels = [self.ref_w] + labels
        r = self.products['xi_measured']['r_grid']
        panels = []
        for lab in labels:
            s = self.w_by[lab]
            xi_lab = lab if lab in self.fits else self.ref_xi
            K = self.kernel(lab, self.z_ref(xi_lab))
            th, w, sig = s['x'], s['y'], s['err']
            keep = self._theta_keep(th) & np.isfinite(w) & (sig > 0)
            f = fit_xi_from_w(K, th[keep], w[keep], sig[keep],
                              self.theta_break_deg, self.gamma_scale)
            q = self.rng.multivariate_normal(f['params'][:3], f['cov3'],
                                             self.n_mc)
            xs = np.array([xi_dpl(r, np.append(qq, f['params'][3]))
                           for qq in q])
            lo16, hi84 = np.percentile(xs, [16, 84], axis=0)
            e = np.sqrt(np.diag(f['cov3']))
            f['err_params'] = np.append(e, 0.0)
            meas = self.xi_by[xi_lab]
            panels.append(dict(
                label=lab, xi_label=xi_lab, fit=f, r=r,
                xi_inf=xi_dpl(r, f['params']), xi_inf_lo=lo16,
                xi_inf_hi=hi84, xi_direct=xi_dpl(r, self.fits[xi_lab]['params']),
                r_meas=meas['x'], xi_meas=meas['y'], err_meas=meas['err'],
                r_range=(math.radians(th[keep].min()) * K.x_quantile(0.16),
                         math.radians(th[keep].max()) * K.x_quantile(0.84))))
            p = f['params']
            self.log(f'inverse {lab:>14s}: gamma1 = {p[1]:.2f} +- {e[1]:.2f}, '
                     f'gamma2 = {p[2]:.2f} +- {e[2]:.2f}, r_b = '
                     f'{math.exp(p[3]):.2f} Mpc/h (fixed), chi2/dof = '
                     f"{f['chi2']:.1f}/{f['dof']}  vs measured {xi_lab}")
        self.products['xi_from_w'] = dict(kind='xi_from_w', panels=panels,
                                          theta_break_deg=self.theta_break_deg,
                                          footprint=self.f_applied)
        return self.products['xi_from_w']

    def run(self):
        self.products_nz()
        self.products_xi_measured()
        self.products_forward()
        self.products_inverse()
        self.products['meta'] = dict(
            kind='meta', ref_xi=self.ref_xi, ref_w=self.ref_w, eta=self.eta,
            r_fit=self.r_fit, theta_range=self.theta_range,
            theta_break_deg=self.theta_break_deg,
            gamma_scale=self.gamma_scale, Om0=self.cosmo.Om0,
            nz_source=self.nz_source, footprint=self.f_applied,
            w_plateau=self.w_plateau)
        return self.products


def _tag(label):
    return re.sub(r'[^0-9A-Za-z.]+', '_', label).strip('_')


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def draw_nz(d, colours, xlim=None, width=COL_W, height=2.4):
    fig, ax = plt.subplots(figsize=(width, height))
    for s in d['slices']:
        ax.plot(d['z'], s['p'], color=colours.get(s['label'], 'k'),
                label=mag_label(s['label']))
    for lab, ze in d['xi_zeff'].items():
        if lab in colours:
            ax.axvline(ze, color=colours[lab], ls=':', lw=0.7)
    zmax = max(s['zmed'] for s in d['slices']) * 2.5
    ax.set(xlabel=r'$z$', ylabel=r'$p(z)$', xlim=xlim or (0, zmax))
    ax.set_ylim(bottom=0)
    ax.legend(loc='upper right')
    _no_grid(ax)
    return fig, ax


def draw_xi_measured(d, colours, width=COL_W, main_h=2.3, strip_h=0.9, ms=2.5):
    """Measured xi(r) with direct fits; strip: log10 ratio to the ref fit."""
    fig = plt.figure(figsize=(width, main_h + strip_h))
    gs = fig.add_gridspec(2, 1, height_ratios=[main_h, strip_h], hspace=0)
    ax, ar = fig.add_subplot(gs[0]), None
    ar = fig.add_subplot(gs[1], sharex=ax)
    ref = next(s for s in d['samples'] if s['label'] == d['ref'])
    r = d['r_grid']
    ref_model = xi_dpl(r, ref['fit']['params'])
    res_all = []
    for s in d['samples']:
        c = colours.get(s['label'], 'k')
        pos = s['xi'] > 0
        ax.errorbar(s['r'][pos], s['xi'][pos], yerr=s['err'][pos], fmt='o',
                    ms=ms, color=c, mec='white', mew=0.4, elinewidth=0.8,
                    zorder=3, label=mag_label(s['label']))
        ax.plot(r, xi_dpl(r, s['fit']['params']), color=c, lw=0.8, zorder=2)
        rm = np.interp(np.log(s['r'][pos]), np.log(r), np.log(ref_model))
        res = np.log10(s['xi'][pos]) - rm / math.log(10)
        res_all.append(res)
        ar.errorbar(s['r'][pos], res,
                    yerr=s['err'][pos] / (s['xi'][pos] * math.log(10)),
                    fmt='o', ms=ms, color=c, mec='white', mew=0.4,
                    elinewidth=0.8, zorder=3)
    ar.axhline(0, color='k', ls=':', lw=0.8)
    for a in (ax, ar):
        a.axvspan(r.min(), d['r_fit'][0], color='0.92', lw=0, zorder=0)
        a.axvspan(d['r_fit'][1], r.max(), color='0.92', lw=0, zorder=0)
    ax.set(xscale='log', yscale='log', ylabel=r'$\xi(r)$')
    ar.set(xscale='log', xlabel=r'$r$ [$h^{-1}$ Mpc]',
           ylabel=r'$\Delta\log_{10}\xi$', xlim=(r.min(), r.max()),
           ylim=_strip_ylim(*res_all, floor=0.2, cap=0.6))
    ar.yaxis.set_major_locator(MaxNLocator(3, prune='both'))
    ax.tick_params(labelbottom=False)
    ax.legend(loc='lower left')
    fig.align_ylabels([ax, ar])
    _no_grid(ax, ar)
    return fig, (ax, ar)


def draw_w_limber(d, colours, xlim=None, width=COL_W, main_h=2.3,
                  strip_h=0.65, ms=2.5, alpha=0.3):
    """Measured w(theta) and the Limber prediction from the reference xi(r).
    Strips: log10(w / w_pred) with stat errors; band = jackknife spread of
    the prediction; dashed = prediction from the slice's own xi(r)."""
    sl = d['slices']
    n = len(sl)
    fig = plt.figure(figsize=(width, main_h + strip_h * n))
    gs = fig.add_gridspec(1 + n, 1, height_ratios=[main_h] + [strip_h] * n,
                          hspace=0)
    ax0 = fig.add_subplot(gs[0])
    raxes = [fig.add_subplot(gs[i + 1], sharex=ax0) for i in range(n)]
    for s in sl:
        c = colours.get(s['label'], 'k')
        tg, m, ms_ = s['theta_grid'], s['w_model'], s['w_model_sig']
        draw_band(ax0, tg, np.clip(m - ms_, m * 1e-3, None), m + ms_, c, alpha)
        ax0.plot(tg, m, color=c, lw=0.9, zorder=2)
        pos = s['w'] > 0
        ax0.errorbar(s['theta'][pos], s['w'][pos], yerr=s['sig'][pos],
                     fmt='o', ms=ms, color=c, mec='white', mew=0.4,
                     elinewidth=0.8, zorder=3, label=mag_label(s['label']))
    ax0.set(xscale='log', yscale='log', ylabel=r'$w(\theta)$')
    ax0.legend(loc='lower left', ncol=2 if n > 4 else 1, markerscale=1.5)

    lim = _strip_ylim(*[s['resid'] for s in sl], floor=0.2, cap=1.0)
    for ax, s in zip(raxes, sl):
        c = colours.get(s['label'], 'k')
        tg = s['theta_grid']
        band = s['w_model_sig'] / (s['w_model'] * math.log(10))
        draw_band(ax, tg, -band, band, c, alpha, zorder=0)
        ax.axhline(0, color='k', lw=0.8, ls=':', zorder=1)
        if s['own'] is not None:
            ax.plot(tg, np.log10(s['own']['model'] / s['w_model']), 'k--',
                    lw=0.8, zorder=2)
        ax.errorbar(s['theta'], s['resid'], yerr=s['resid_err'], fmt='o',
                    ms=ms, color=c, mec='white', mew=0.4, elinewidth=0.8,
                    zorder=3)
        ax.set_ylim(*lim)
        ax.yaxis.set_major_locator(MaxNLocator(3, prune='both'))
        ax.text(0.985, 0.92, mag_label(s['label']), transform=ax.transAxes,
                fontsize=6.5, ha='right', va='top',
                bbox=dict(fc='white', ec='none', alpha=0.7, pad=0.5))
    for a in [ax0] + raxes[:-1]:
        a.tick_params(labelbottom=False)
    raxes[-1].set(xscale='log', xlabel=r'$\theta$ [deg]')
    if xlim:
        ax0.set_xlim(*xlim)
    else:
        tg = sl[0]['theta_grid']
        ax0.set_xlim(tg.min(), tg.max())
    raxes[len(raxes) // 2].set_ylabel(r'$\Delta\log_{10} w$')
    fig.align_ylabels([ax0] + raxes)
    _no_grid(ax0, *raxes)
    return fig, {'main': ax0, 'residuals': raxes}


def draw_xi_from_w(d, colours, width=PAGE_W, main_h=2.0, strip_h=0.8, ms=2.5,
                   alpha=0.3):
    """One column per w(theta) slice: Limber-inferred xi(r) (band) against
    the measured xi(r) (points) and its direct fit (black dashed).
    Strip: log10 ratio to the direct fit."""
    P = d['panels']
    n = len(P)
    fig = plt.figure(figsize=(width, main_h + strip_h))
    gs = fig.add_gridspec(2, n, height_ratios=[main_h, strip_h], hspace=0,
                          wspace=0.08)
    axes = []
    for j, p in enumerate(P):
        ax = fig.add_subplot(gs[0, j], sharey=axes[0][0] if axes else None)
        ar = fig.add_subplot(gs[1, j], sharex=ax,
                             sharey=axes[0][1] if axes else None)
        axes.append((ax, ar))
        c = colours.get(p['label'], 'k')
        r = p['r']
        draw_band(ax, r, p['xi_inf_lo'], p['xi_inf_hi'], c, alpha)
        ax.plot(r, p['xi_inf'], color=c, lw=1.0)
        ax.plot(r, p['xi_direct'], 'k--', lw=0.8)
        pos = p['xi_meas'] > 0
        rm, xm, em = p['r_meas'][pos], p['xi_meas'][pos], p['err_meas'][pos]
        ax.errorbar(rm, xm, yerr=em, fmt='o', ms=ms, color='k', mfc='white',
                    mew=0.6, elinewidth=0.8, zorder=3)
        ld = np.log(p['xi_direct'])
        draw_band(ar, r, np.log10(p['xi_inf_lo']) - ld / math.log(10),
                  np.log10(p['xi_inf_hi']) - ld / math.log(10), c, alpha)
        ar.plot(r, np.log10(p['xi_inf'] / p['xi_direct']), color=c, lw=1.0)
        ar.axhline(0, color='k', ls='--', lw=0.8)
        dm = np.interp(np.log(rm), np.log(r), ld)
        ar.errorbar(rm, np.log10(xm) - dm / math.log(10),
                    yerr=em / (xm * math.log(10)), fmt='o', ms=ms, color='k',
                    mfc='white', mew=0.6, elinewidth=0.8, zorder=3)
        for a in (ax, ar):
            a.axvspan(r.min(), p['r_range'][0], color='0.92', lw=0, zorder=0)
            a.axvspan(p['r_range'][1], r.max(), color='0.92', lw=0, zorder=0)
            a.axvline(math.exp(p['fit']['params'][3]), color='grey', ls=':',
                      lw=0.6)
        ax.set(xscale='log', yscale='log', xlim=(r.min(), r.max()))
        ar.set(xscale='log', xlabel=r'$r$ [$h^{-1}$ Mpc]', ylim=(-1, 1))
        ar.yaxis.set_major_locator(MaxNLocator(3, prune='both'))
        ax.tick_params(labelbottom=False)
        ax.text(0.95, 0.95, mag_label(p['label']), transform=ax.transAxes,
                ha='right', va='top', fontsize=7)
        if p['xi_label'] != p['label']:
            ax.text(0.95, 0.83, r'$\xi$: ' + mag_label(p['xi_label']),
                    transform=ax.transAxes, ha='right', va='top', fontsize=6)
        if j:
            ax.tick_params(labelleft=False)
            ar.tick_params(labelleft=False)
    axes[0][0].set_ylabel(r'$\xi(r)$')
    axes[0][1].set_ylabel(r'$\Delta\log_{10}\xi$')
    fig.align_ylabels([axes[0][0], axes[0][1]])
    _no_grid(*[a for pair in axes for a in pair])
    return fig, axes


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def pm(v, e, nd=2):
    return rf'${v:.{nd}f} \pm {e:.{nd}f}$'


def write_tables(res, path, verbose=True):
    meas = res['xi_measured']['samples']
    inv = res['xi_from_w']['panels']
    fwd = next(v for k, v in res.items() if k.startswith('w_limber_'))
    L = [r'\begin{table}', r'\centering',
         r'\caption{Double-power-law fits to the Magneticum $\xi(r)$: '
         r'measured directly (jackknife errors) and inferred from '
         r'$w(\theta)$ through Limber ($r_b$ fixed by '
         rf"$\theta_b = {res['xi_from_w']['theta_break_deg']:g}$\,deg).}}",
         r'\label{tab:magneticum_xi}',
         r'\begin{tabular}{llccccc}', r'\hline',
         r'Sample & $\xi$ from & $\gamma_1$ & $\gamma_2$ & '
         r'$r_b$ [$h^{-1}$Mpc] & $\xi(r_b)$ & $\chi^2/\nu$ \\', r'\hline']
    for s in meas:
        p, e, f = s['fit']['params'], s['fit']['err_params'], s['fit']
        L.append(rf"{mag_label(s['label'])} & $\xi(r)$ & {pm(p[1], e[1])} & "
                 rf"{pm(p[2], e[2])} & {pm(math.exp(p[3]), math.exp(p[3]) * e[3])} & "
                 rf"{pm(math.exp(p[0]), math.exp(p[0]) * e[0], 3)} & "
                 rf"{f['chi2']:.1f}/{f['dof']} \\")
    L.append(r'\hline')
    for p_ in inv:
        p, e, f = p_['fit']['params'], p_['fit']['err_params'], p_['fit']
        L.append(rf"{mag_label(p_['label'])} & $w(\theta)$ & {pm(p[1], e[1])}"
                 rf" & {pm(p[2], e[2])} & ${math.exp(p[3]):.2f}$ & "
                 rf"{pm(math.exp(p[0]), math.exp(p[0]) * e[0], 3)} & "
                 rf"{f['chi2']:.1f}/{f['dof']} \\")
    L += [r'\hline', r'\end{tabular}', r'\end{table}', '',
          r'\begin{table}', r'\centering',
          r'\caption{Limber prediction of $w(\theta)$ from the measured '
          rf"$\xi(r)$ of {mag_label(fwd['ref_xi'])}: $\chi^2$ with "
          r'diagonal data and jackknife model errors.}',
          r'\label{tab:magneticum_limber}',
          r'\begin{tabular}{lccc}', r'\hline',
          r'Slice & $z_{\rm med}$ & $\chi^2$ & $N$ \\', r'\hline']
    for s in fwd['slices']:
        L.append(rf"{mag_label(s['label'])} & ${s['zmed']:.3f}$ & "
                 rf"${s['chi2']:.1f}$ & {s['n_points']} \\")
    L += [r'\hline', r'\end{tabular}', r'\end{table}']
    with open(path, 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    if verbose:
        print('wrote', path)
    return path


# ---------------------------------------------------------------------------
def make_all(res, plot_dir, use_tex=True, cmap='inferno', show=False):
    """Draw every figure and the tables from a products dict (or pickle)."""
    use_mnras_style(use_tex)
    os.makedirs(plot_dir, exist_ok=True)
    labels = [s['label'] for s in res['nz']['slices']]
    labels += [s['label'] for s in res['xi_measured']['samples']]
    colours = slice_colours(labels, cmap=cmap)
    written = []

    def save(fig, name):
        fig.savefig(os.path.join(plot_dir, name))
        written.append(name)

    save(draw_nz(res['nz'], colours)[0], 'nz.pdf')
    save(draw_xi_measured(res['xi_measured'], colours)[0], 'xi_measured.pdf')
    for k in [k for k in res if k.startswith('w_limber_')]:
        save(draw_w_limber(res[k], colours)[0], f'{k}.pdf')
    save(draw_xi_from_w(res['xi_from_w'], colours)[0], 'xi_from_w.pdf')
    write_tables(res, os.path.join(plot_dir, 'magneticum_tables.tex'),
                 verbose=False)
    written.append('magneticum_tables.tex')
    print('wrote', ', '.join(written), 'to', plot_dir)
    if show:
        plt.show()
    else:
        plt.close('all')
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--xi-dir', default=XI_DIR)
    ap.add_argument('--w-dir', default=W_DIR)
    ap.add_argument('--plot-dir', default=PLOT_DIR)
    ap.add_argument('--nz', default=NZ_FILE, help='n(z) npz (--make-nz)')
    ap.add_argument('--make-nz', action='store_true',
                    help='build the n(z) file from --parquet and exit')
    ap.add_argument('--parquet', default=PARQUET)
    ap.add_argument('--ref-xi', default='18.5<Z<19.5')
    ap.add_argument('--ref-w', default='18.5<Z<19.5')
    ap.add_argument('--eta', type=float, default=0.0,
                    help='xi(r,z) = xi(r,z_eff) [(1+z)/(1+z_eff)]^-eta')
    ap.add_argument('--rmin', type=float, default=0.1)
    ap.add_argument('--rmax', type=float, default=20.0)
    ap.add_argument('--thmin', type=float, default=None)
    ap.add_argument('--thmax', type=float, default=None)
    ap.add_argument('--theta-break', type=float, default=1.1)
    ap.add_argument('--footprint', choices=('auto', 'on', 'off'),
                    default='auto')
    ap.add_argument('--redraw', metavar='PICKLE',
                    help='re-draw figures from a saved pickle')
    ap.add_argument('--no-tex', action='store_true')
    a = ap.parse_args()

    if a.redraw:
        with open(a.redraw, 'rb') as fh:
            res = pickle.load(fh)
        make_all(res, a.plot_dir, use_tex=not a.no_tex)
        return
    if a.make_nz:
        sel = [(s['label'], s['lo'], s['hi'])
               for s in load_w(a.w_dir) + load_xi(a.xi_dir)]
        make_nz_file(a.parquet, a.nz, sel)
        return

    cmp = MagneticumLimberComparison(
        a.xi_dir, a.w_dir, a.nz, ref_xi=a.ref_xi, ref_w=a.ref_w, eta=a.eta,
        r_fit=(a.rmin, a.rmax), theta_range=(a.thmin, a.thmax),
        theta_break_deg=a.theta_break, footprint=a.footprint)
    res = cmp.run()
    os.makedirs(a.plot_dir, exist_ok=True)
    with open(os.path.join(a.plot_dir, 'magneticum_results.pkl'), 'wb') as fh:
        pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
    make_all(res, a.plot_dir, use_tex=not a.no_tex)


if __name__ == '__main__':
    matplotlib.use('Agg')
    main()
