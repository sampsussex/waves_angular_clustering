"""
Fit n(z | apparent Z magnitude) templates for WAVES clustering.

  1. Build a target n(z) for each Z-magnitude slice from ONE source:
       'lf_jl_gama'    - evolving Schechter LF forward model, Loveday et al.
                         2012 GAMA z-band fit (linear P+Q evolution, h=1)
       'lf_aasdh_gama' - evolving Schechter LF forward model, AASDH GAMA-III
                         VISTA Z fit (linear P+Q evolution, h=1)
       'lf_fdf'     - evolving Schechter LF forward model, FORS Deep Field
                      rest-frame z' LF of Gabasch et al. 2006, A&A 448, 101
                      (ln(1+z) / (1+z)^b evolution, H0=70)
       'mock'       - SHARKS deep lightcone (complete only to z < 0.8, Z < 21.25)
       'magneticum' - Magneticum Euclid lightcone
       'photoz'     - WAVES-N photometric redshifts
  2. Fit   n(z) = A z^alpha exp[-(z/zc)^beta]   to each slice independently.
  3. Print the parameters and a paste-ready BE_PARAMS_BY_MAG_BIN dict.
  4. Save one figure per fitted source: per-slice data + fit, other sources overlaid,
     plus nz_summary.png: every source per slice, no template fits.

    python nz_templates.py              # normal run
    python nz_templates.py --selftest   # check the maths on synthetic data
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import gamma, gammaincc, gammainc
from astropy.cosmology import FlatLambdaCDM
from astropy import units as u

# --- repo paths: figures -> plots/n_z/, small outputs -> results/n_z/,
# local data/caches -> $WAVES_DATA (default: <repo>/data, git-ignored)
import os
from pathlib import Path
_HERE = Path(globals().get('__file__', Path.cwd() / '_')).resolve().parent
REPO_DIR = next((p for p in (_HERE, *_HERE.parents) if (p / '.git').exists()), _HERE)
PLOT_DIR = REPO_DIR / 'plots' / 'n_z'
RESULTS_DIR = REPO_DIR / 'results' / 'n_z'
DATA_DIR = Path(os.environ.get('WAVES_DATA', REPO_DIR / 'data'))


def plot_path(name):
    """Bare file names go to PLOT_DIR; names with a directory are kept."""
    p = Path(name)
    if p.parent != Path('.'):
        return p
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    return PLOT_DIR / p


def results_path(name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / name
# ---------------------------------------------------------------------------

# ============================== settings ==============================
SHARKS_PATH = "/Users/sp624AA/Downloads/groupfinding_comp_mocks/fibre_incomplete_mocks.parquet"
PHOTOZ_PATH = "/Users/sp624AA/Downloads/qmost_spv/WAVES-N_Photoz_Combined_Sabine Bellstedt_v3.parquet"
PHOTOM_PATH = "/Users/sp624AA/Downloads/waves_data/reduced_cats/WAVES_N_Z_2125_reduced.parquet"
STARGAL_PATH = "/Users/sp624AA/Downloads/waves_data/WAVES-N_d1m3p1f1_Z22_stargal.parquet"
MAGN_PATH = "/Users/sp624AA/Downloads/euclid_lightcone/parquet/galaxies.parquet"
Z_MAGN_MAX = 2.0     # lightcone runs to z ~ 2 (zslice max is 1.99)
Z_PLOT = 2.0
FIT_SOURCES = None # None = fit every loaded source, or e.g. ("mock", "magneticum")

MAG_EDGES = np.array([16, 17.5, 18.5, 19.5, 20.5, 21.25, 22])
MAGLIM = 21.25                 # flux limit of both mock and photo-z sample
Z_MOCK_MAX = 0.8               # mock redshift completeness limit
Z_PHOTOZ_MAX = 1.2             # histogram range for photo-zs
DZ = 0.02                      # histogram bin width
WD = (339.0, 351.0, -35.0, -30.0)   # WAVES-Deep-like mock footprint (RA/Dec)

# Error model for histograms: Poisson (+) LSS_FRAC*density (+) FLOOR_FRAC*peak
LSS_FRAC, FLOOR_FRAC = 0.05, 0.01
# Fit bounds for (alpha, zc, beta)
BOUNDS = ((0.1, 1e-4, 0.2), (8.0, 5.0, 8.0))

# VISTA-Z K(z) polynomial in (z - 0.1), DEVILS fit. Used by BOTH LF models:
# Gabasch et al. (2006) publish no K-corrections (their rest-frame mags come
# from each galaxy's best-fit photo-z SED), so there is nothing to take from them.
#KCOEFFS_VISTA_Z = (0.938327, -1.719041, 1.187698, -0.255343, -0.017879)
KCOEFFS_VISTA_Z = (0.0, 0.0)

# Which LF to use for the FDF model: Gabasch+06 Table 9, z' band.
#   Case 1: FDF only, <z> ~ 0.65-2.26
#   Case 2: FDF only, <z> ~ 0.65-3.21
#   Case 3: FDF <z> ~ 0.65-2.26 + bright end of SDSS local LF (Blanton+03)
# Case 3 is anchored at low z, which is where most WAVES galaxies are.
FDF_CASE = 3

# AASDH GAMA LF: GAMA-III VISTA Z, 0.002 < z < 0.5, rest-frame band at z0=0,
# H0=100, Om=0.3/OL=0.7, kcorrect. From
# GIII_Z_z0002_z05_Z0_H100_Olam07_kcorrect_spec_all_lf_dec.h5
# Evolution assumed in the same convention as the code: M*(z) = M*0 - Q z,
# phi*(z) = phi*0 10^(0.4 P z).  P = 1.625 +/- 0.575, Q = -0.079 +/- 0.275.
AASDH_GAMA_LF = dict(Mstar0=-21.814943193345457, alpha=-1.3166859304357672,
                     log_phistar0=np.log10(0.004938332759020672),
                     P=1.625, Q=-0.07874999999999996, Mmax=-13.5, Mmin=-24.25)

# Display names for legends
LABELS = {"lf_jl_gama": "JL GAMA LF", "lf_aasdh_gama": "AASDH GAMA LF",
          "lf_fdf": f"LF FDF (Gabasch+06, case {FDF_CASE})",
          "mock": "SHARKS mock", "magneticum": "Magneticum", "photoz": "WAVES-N photo-z"}

# Overlaid sources drawn as points with error bars (value = marker), not lines
SCATTER_SOURCES = {"mock": "s", "magneticum": "^", "photoz": "D"}


def label(lo, hi):
    return f"{lo:g}-{hi:g}"


# ============================== data =================================
def load_sharks_mock(path):
    cols = ["ra", "dec", "redshift_observed", "mass_stellar_total", "mag_Z_VISTA"]
    df = pd.read_parquet(path, columns=cols)
    keep = ((df.mass_stellar_total > 1e8) & (df.mag_Z_VISTA > -99)
            & (df.mag_Z_VISTA < MAGLIM) & (df.redshift_observed < Z_MOCK_MAX)
            & df.ra.between(WD[0], WD[1], inclusive="neither")
            & df.dec.between(WD[2], WD[3], inclusive="neither"))
    df = df[keep]
    print(f"SHARKS mock: {len(df)} galaxies, median z = {df.redshift_observed.median():.3f}")
    return df["redshift_observed"].to_numpy(), df["mag_Z_VISTA"].to_numpy()


def load_magneticum(path, maglim=MAG_EDGES[-1]):
    df = pd.read_parquet(path, columns=["z_obs", "mdust_z"])
    df = df[np.isfinite(df.z_obs) & np.isfinite(df.mdust_z) & (df.mdust_z < maglim)]
    print(f"Magneticum: {len(df)} galaxies, Z<{maglim:g}, median z = {df.z_obs.median():.3f}")
    return df["z_obs"].to_numpy(), df["mdust_z"].to_numpy()


def load_waves_photoz(photoz_path, photom_path, stargal_path):
    """Quality-masked photo-zs x Z-band photometry x star/galaxy = 'galaxy'."""
    pz = pd.read_parquet(photoz_path, columns=[
        "uberID", "zphot_invar", "starmask", "ghostmask", "mask", "class", "duplicate"])
    pz = pz[(pz["mask"] == 0) & (pz.starmask == 0) & (pz.ghostmask == 0)
            & (pz["class"] != "artefact") & (pz.duplicate == 0)]
    ph = pd.read_parquet(photom_path, columns=["uberID", "mag_Zt"])
    ph = ph[ph.mag_Zt < MAGLIM]
    sg = pd.read_parquet(stargal_path, columns=["uberID", "stargal"])
    sg = sg[sg.stargal.astype(str).str.strip().str.lower() == "galaxy"]
    for t in (pz, ph, sg):                    # cast ALL sides or merge matches nothing
        t["uberID"] = t["uberID"].astype("int64")
    df = ph.merge(pz, on="uberID").merge(sg, on="uberID")   # inner joins
    print(f"WAVES-N photo-z: {len(df)} galaxies after masks, Z<{MAGLIM:g}, stargal")
    return df["zphot_invar"].to_numpy(), df["mag_Zt"].to_numpy()


# ======================= Schechter forward models =====================
def upper_gamma(s, x):
    """Unnormalised upper incomplete gamma Gamma(s, x), vectorised, valid for
    negative non-integer s via Gamma(s,x) = [Gamma(s+1,x) - x^s e^-x] / s."""
    x = np.asarray(x, float)
    if s > 0:
        return gamma(s) * gammaincc(s, x)
    return (upper_gamma(s + 1, x) - x ** s * np.exp(-x)) / s

def coverage(par, zmax):
    """Fraction of the unit-area BE template lying below zmax."""
    return float(gammainc((par["alpha"] + 1) / par["beta"],
                          (zmax / par["zc"]) ** par["beta"]))

def zmax_of(t):
    """Upper edge of a source's histogram/grid."""
    return t["z"][-1] + 0.5 * (t["z"][1] - t["z"][0])


class SchechterNzModel:
    """dN/dz per deg^2 for galaxies with mag_lo <= Z < mag_hi, from a Schechter
    LF with M*(z) = M*0 - Q z and phi*(z) = phi*0 10^(0.4 P z). h=1 units
    (H0=100). Defaults are the JL GAMA LF; pass **AASDH_GAMA_LF for the other.
    The LF is only used over Mmin <= M <= Mmax (its fitted range).
    Subclasses override mstar()/phistar() for other evolution laws; H0 sets
    the units the LF parameters are quoted in."""

    def __init__(self, Mstar0=-21.22 + 0.1 * 1.7,   # Loveday+12 Table 5 z-band: M*(z0=0.1) = -21.22, shifted to z=0
                 alpha=-1.07,
                 log_phistar0=np.log10(0.0126),    # phi* = 1.26e-2 h^3 Mpc^-3  (log = -1.8996)
                 P=-0.5, Q=1.7, Mmax=-17.0, Mmin=-25.0, Om0=0.3, H0=100.0,
                 kcoeffs=KCOEFFS_VISTA_Z, kz0=0.1):
        self.cosmo = FlatLambdaCDM(H0=H0, Om0=Om0)
        self.Mstar0, self.alpha, self.P, self.Q, self.Mmax = Mstar0, alpha, P, Q, Mmax
        self.Mmin = Mmin
        self.phistar0 = 10 ** log_phistar0
        self.kcoeffs, self.kz0 = np.asarray(kcoeffs), kz0

    def mstar(self, z):
        return self.Mstar0 - self.Q * z

    def phistar(self, z):
        return self.phistar0 * 10 ** (0.4 * self.P * z)

    def kcorr(self, z):
        return np.polyval(self.kcoeffs, np.asarray(z) - self.kz0)

    def n_brighter(self, Mlim, z):
        """Comoving number density [Mpc^-3] of galaxies with M < Mlim at z."""
        return self.phistar(z) * upper_gamma(self.alpha + 1,
                                             10 ** (0.4 * (self.mstar(z) - Mlim)))

    def dNdz(self, z, mag_lo, mag_hi):
        z = np.asarray(z, float)
        dm_k = self.cosmo.distmod(z).value + self.kcorr(z)      # m = M + DM + K
        dV = self.cosmo.differential_comoving_volume(z).to(u.Mpc ** 3 / u.deg ** 2).value

        def n(m):   # clipped to [Mmin, Mmax]: don't extrapolate the LF fit
            return self.n_brighter(np.clip(m - dm_k, self.Mmin, self.Mmax), z)
        return np.clip(n(mag_hi) - n(mag_lo), 0, None) * dV


class GabaschNzModel(SchechterNzModel):
    """LF FDF. Rest-frame z' LF of Gabasch et al. 2006 (A&A 448, 101), eq. 1:
        M*(z)   = M*0 + a ln(1+z)
        phi*(z) = phi*0 (1+z)^b,   alpha = -1.33 fixed.
    Parameters from their Table 9 (z' band). Their cosmology is
    Om=0.3, OL=0.7, H0=70, AB mags, so the model runs at H0=70; dN/dz per
    deg^2 is an observable and does not depend on the choice of h.

    band_offset converts their rest-frame SDSS z' to rest-frame VISTA Z:
    M_Z = M_z' + band_offset. Default 0 (the filters are close; the colour
    term is a few hundredths of a mag for typical galaxies)."""

    # case: (a, b, M*0 [mag, H0=70], phi*0 [Mpc^-3, H0=70])
    CASES = {1: (-0.28, -0.42, -22.77, 0.0027),
             2: (-0.49, -0.70, -22.62, 0.0035),
             3: (-0.81, -0.63, -22.22, 0.0033)}

    def __init__(self, case=FDF_CASE, alpha=-1.33, band_offset=0.0,
                 Mmax=-13.5 + 5 * np.log10(0.7),   # same faint clip as GAMA, in H0=70 mags
                 Om0=0.3, kcoeffs=KCOEFFS_VISTA_Z, kz0=0.1):
        a, b, M0, phi0 = self.CASES[case]
        super().__init__(Mstar0=M0 + band_offset, alpha=alpha,
                         log_phistar0=np.log10(phi0), P=0.0, Q=0.0, Mmax=Mmax,
                         Om0=Om0, H0=70.0, kcoeffs=kcoeffs, kz0=kz0)
        self.case, self.a, self.b = case, a, b

    def mstar(self, z):
        return self.Mstar0 + self.a * np.log1p(z)

    def phistar(self, z):
        return self.phistar0 * (1 + np.asarray(z)) ** self.b


# ====================== per-slice target n(z) =========================
def targets_from_catalogue(z, mag, zmax, edges=MAG_EDGES, maglim=MAGLIM,
                           min_count=200, verbose=True):
    """Unit-area histogram over [0, zmax] per slice, with errors."""
    bins = np.arange(0.0, zmax + DZ / 2, DZ)
    centres = 0.5 * (bins[:-1] + bins[1:])
    ok = np.isfinite(z) & np.isfinite(mag) & (z >= 0) & (z < zmax)
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi > maglim:        # slice not fully inside the flux limit
            if verbose:
                print(f"  skip {label(lo, hi)}: extends past Z < {maglim:g}")
            continue
        zs = z[ok & (mag >= lo) & (mag < hi)]
        if zs.size < min_count:
            if verbose:
                print(f"  skip {label(lo, hi)}: only {zs.size} objects")
            continue
        counts, _ = np.histogram(zs, bins)
        norm = counts.sum() * DZ
        dens = counts / norm
        sigma = np.sqrt(np.maximum(counts, 1) / norm ** 2
                        + (LSS_FRAC * dens) ** 2 + (FLOOR_FRAC * dens.max()) ** 2)
        out[label(lo, hi)] = dict(z=centres, density=dens, sigma=sigma,
                                  zmed=float(np.median(zs)), n=zs.size)
    return out


def targets_from_model(model, edges=MAG_EDGES, tail=1e-3, npts=300, name=None):
    """Model n(z) per slice on a uniform grid reaching the (1-tail) quantile."""
    zf = np.linspace(1e-3, 3.0, 3000)
    out = {}
    if name:
        print(f"{name}: surface density and median z per slice")
    for lo, hi in zip(edges[:-1], edges[1:]):
        d = model.dNdz(zf, lo, hi)
        cdf = np.concatenate([[0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(zf))])
        total = cdf[-1]                      # galaxies per deg^2 in the slice
        if total <= 0:
            continue
        cdf /= total
        dz = np.interp(1 - tail, cdf, zf) / npts
        zg = (np.arange(npts) + 0.5) * dz
        dens = model.dNdz(zg, lo, hi)
        zmed = float(np.interp(0.5, cdf, zf))
        out[label(lo, hi)] = dict(z=zg, density=dens / (dens.sum() * dz), sigma=None,
                                  zmed=zmed, n=float(total))
        if name:
            print(f"  {label(lo, hi):>11}: {total:9.1f} /deg^2, median z = {zmed:.3f}")
    return out


# ============================== fitting ===============================
def template(z, alpha, zc, beta):
    """A z^alpha exp[-(z/zc)^beta], unit area over [0, inf)."""
    A = beta / (zc ** (alpha + 1) * gamma((alpha + 1) / beta))
    return A * z ** alpha * np.exp(-(z / zc) ** beta)


def template_on_grid(z, alpha, zc, beta):
    """Same shape, renormalised over the (uniform) fitting grid with the same
    rule used for the data (sum * dz). Because data and template are
    normalised over the SAME range, truncation at z_max biases nothing."""
    f = z ** alpha * np.exp(-(z / zc) ** beta)
    return f / (f.sum() * (z[1] - z[0]))


def fit_slice(t, fix=None):
    """Least-squares fit of one slice from a grid of data-seeded starts
    (the template has a soft alpha-zc-beta degeneracy). `fix` holds any
    of alpha/zc/beta at fixed values."""
    fix = fix or {}
    names = ("alpha", "zc", "beta")
    free = [n for n in names if n not in fix]
    lo = [BOUNDS[0][names.index(n)] for n in free]
    hi = [BOUNDS[1][names.index(n)] for n in free]

    def f(z, *p):
        par = {**dict(zip(free, p)), **fix}
        return template_on_grid(z, par["alpha"], par["zc"], par["beta"])

    z, y, s = t["z"], t["density"], t["sigma"]
    zpk = max(z[np.argmax(y)], z[1])
    best = None
    for a0 in (1.0, 1.5, 2.0, 3.0):
        for b0 in (1.0, 1.5, 2.5, 3.5):
            st = {"alpha": a0, "beta": b0, **fix}
            if "zc" in fix and "alpha" not in fix:
                st["alpha"] = st["beta"] * (zpk / fix["zc"]) ** st["beta"]
            # mode of the template: z_peak = zc (alpha/beta)^(1/beta)
            st.setdefault("zc", zpk * (st["beta"] / st["alpha"]) ** (1 / st["beta"]))
            p0 = np.clip([st[n] for n in free], lo, hi)
            try:
                popt, pcov = curve_fit(f, z, y, p0=p0, sigma=s, absolute_sigma=s is not None,
                                       bounds=(lo, hi), maxfev=20000)
            except (RuntimeError, ValueError):
                continue
            r = y - f(z, *popt)
            chi2 = float(np.sum((r / s) ** 2 if s is not None else r ** 2))
            if best is None or chi2 < best[0]:
                best = (chi2, popt, pcov)
    if best is None:
        return None
    chi2, popt, pcov = best
    par = {**dict(zip(free, popt)), **fix}
    err = dict.fromkeys(names, 0.0)
    err.update(zip(free, np.sqrt(np.diag(pcov))))
    at_bound = [n for n, v, l, h in zip(free, popt, lo, hi) if np.isclose(v, l) or np.isclose(v, h)]
    return dict(par=par, err=err, chi2=chi2, ndof=len(z) - len(free),
                weighted=s is not None, fixed=list(fix), at_bound=at_bound)


def fit_all(targets, pin_zc=()):
    """Fit every slice. Slices named in pin_zc get zc fixed at their median z
    (Baugh & Efstathiou-style anchor that tames the degeneracy)."""
    res = {}
    for lab, t in targets.items():
        fit = fit_slice(t, {"zc": t["zmed"]} if lab in pin_zc else None)
        if fit is None:
            print(f"  fit FAILED for {lab}")
            continue
        if fit["at_bound"]:
            print(f"  WARNING {lab}: {fit['at_bound']} at fit bound -- degenerate; "
                  f"consider pinning zc to the median for this slice")
        res[lab] = fit
    return res


def print_results(res, name=""):
    print(f"\n=== BE fits to: {LABELS.get(name, name)} ===")
    print(f"{'slice':>11} {'alpha':>14} {'zc':>14} {'beta':>14} {'z_peak':>7} {'chi2/ndof':>10}")
    for lab, r in res.items():
        p, e = r["par"], r["err"]
        zpk = p["zc"] * (p["alpha"] / p["beta"]) ** (1 / p["beta"])
        cell = lambda n: f"{p[n]:.3f}" + ("(fix)" if n in r["fixed"] else f"±{e[n]:.3f}")
        c2 = f"{r['chi2'] / r['ndof']:.2f}" if r["weighted"] else "unweighted"
        print(f"{lab:>11} {cell('alpha'):>14} {cell('zc'):>14} {cell('beta'):>14} {zpk:7.3f} {c2:>10}")
    # NOTE the (zc, alpha, beta, norm) order expected by the clustering code
    print(f"\nBE_PARAMS_BY_MAG_BIN_{name.upper()} = {{")
    for lab, r in res.items():
        lo, hi = lab.split("-")
        p = r["par"]
        print(f"    '{lo}<Z<{hi}': ({p['zc']:.4f}, {p['alpha']:.4f}, {p['beta']:.4f}, 1.0),")
    print("}")


# ============================== the plot ==============================
STYLE = {"lf_jl_gama": dict(color="C0", ls="-"), "lf_aasdh_gama": dict(color="C9", ls="--"),
         "lf_fdf": dict(color="C4", ls=":"),
         "mock": dict(color="C1", ls="-"), "photoz": dict(color="C2", ls="-."),
         "magneticum": dict(color="C3", ls="--")}


def _scale(all_res, sources, src, lab):
    """Fraction of src's own BE fit lying inside its z-range (makes the curve
    unit area over [0, inf)); None if that source/slice has no fit."""
    r = all_res.get(src, {}).get(lab)
    return None if r is None else coverage(r["par"], zmax_of(sources[src][lab]))


def _draw_source(ax, name, s, k, label=None):
    """Catalogues in SCATTER_SOURCES as points with error bars, others as lines."""
    label = label or LABELS.get(name, name)
    if name in SCATTER_SOURCES and s["sigma"] is not None:
        ax.errorbar(s["z"], s["density"] * k, yerr=s["sigma"] * k,
                    fmt=SCATTER_SOURCES[name], ms=2.5, lw=0.6, alpha=0.8,
                    color=STYLE[name]["color"], label=label)
    else:
        ax.plot(s["z"], s["density"] * k, lw=1.3, label=label, **STYLE[name])


def plot_fits(all_res, sources, fitted, z_plot=2.0, fname="nz_fits.png"):
    """One panel per slice. Every source is scaled by the fraction of ITS OWN
    BE fit that lies inside its z-range, so all curves are unit area over
    [0, inf) and directly comparable to the black template, with no common cap."""
    res = all_res[fitted]
    labs = list(res)
    fig, axes = plt.subplots(1, len(labs), figsize=(3.0 * len(labs), 3.2), squeeze=False)
    for ax, lab in zip(axes[0], labs):
        t, p = sources[fitted][lab], res[lab]["par"]
        kf = _scale(all_res, sources, fitted, lab)
        ax.errorbar(t["z"], t["density"] * kf,
                    yerr=None if t["sigma"] is None else t["sigma"] * kf,
                    fmt="o", ms=2, lw=0.6, color=STYLE[fitted]["color"],
                    label=f"{LABELS.get(fitted, fitted)} (fitted)")
        for name, tg in sources.items():
            kn = _scale(all_res, sources, name, lab) if lab in tg else None
            if name != fitted and kn is not None:
                _draw_source(ax, name, tg[lab], kn)
        zz = np.linspace(1e-3, z_plot, 400)
        ax.plot(zz, template(zz, **p), "k-", lw=1.4, label="template fit")
        ax.axvspan(zmax_of(t), z_plot, color="0.9", zorder=0)   # fit extrapolated here
        ax.set(title=lab, xlabel="z", xlim=(0, z_plot), ylim=(0, None))
    axes[0][0].set_ylabel("n(z)  [unit area over all z]")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(plot_path(fname), dpi=200)
    print(f"Saved {fname}")


def plot_summary(all_res, sources, z_plot=2.0, fname="nz_summary.png"):
    """Every source in every slice it has, no template fits. Same scaling as
    plot_fits where a fit exists; otherwise unit area over the source's own
    z-range (marked '*' in the legend, since it is not directly comparable)."""
    labs = [label(lo, hi) for lo, hi in zip(MAG_EDGES[:-1], MAG_EDGES[1:])
            if any(label(lo, hi) in tg for tg in sources.values())]
    fig, axes = plt.subplots(1, len(labs), figsize=(3.0 * len(labs), 3.2), squeeze=False)
    for ax, lab in zip(axes[0], labs):
        for name, tg in sources.items():
            if lab not in tg:
                continue
            k = _scale(all_res, sources, name, lab)
            _draw_source(ax, name, tg[lab], 1.0 if k is None else k,
                         label=LABELS.get(name, name) + ("*" if k is None else ""))
        ax.set(title=lab, xlabel="z", xlim=(0, z_plot), ylim=(0, None))
        ax.legend(fontsize=6)
    axes[0][0].set_ylabel("n(z)  [unit area over all z]")
    fig.tight_layout()
    fig.savefig(plot_path(fname), dpi=200)
    print(f"Saved {fname}")


# ============================== self-test =============================
def self_test():
    from scipy.integrate import quad
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")

    print("1. incomplete gamma recurrence vs direct integration")
    for s in (-0.07, -0.31669, -0.33):    # alpha+1 for JL GAMA, AASDH GAMA, FDF
        for x in (1e-3, 0.3, 2.0, 10.0):
            direct = quad(lambda t: t ** (s - 1) * np.exp(-t), x, np.inf)[0]
            check(f"s={s}, x={x}", np.isclose(upper_gamma(s, x), direct, rtol=1e-6),
                  f"{float(upper_gamma(s, x)):.6g} vs {direct:.6g}")

    print("2. n(<Mlim) vs brute-force integral of the Schechter LF over M")
    for mname, m in (("JL GAMA", SchechterNzModel()),
                     ("AASDH GAMA", SchechterNzModel(**AASDH_GAMA_LF)),
                     ("FDF", GabaschNzModel())):
        for z, Ml in ((0.1, -19.0), (0.5, -21.0), (1.5, -22.0)):
            Ms, ps = m.mstar(z), m.phistar(z)
            phi = lambda M: 0.4 * np.log(10) * ps * 10 ** (0.4 * (Ms - M) * (m.alpha + 1)) \
                * np.exp(-10 ** (0.4 * (Ms - M)))
            direct = quad(phi, -30, Ml)[0]
            check(f"{mname} z={z}, M<{Ml}", np.isclose(m.n_brighter(Ml, z), direct, rtol=1e-6))

    print("3. FDF evolution law reproduces Gabasch+06 eq. 1")
    g = GabaschNzModel(case=2)
    check("M*(0) = M*0, phi*(0) = phi*0",
          np.isclose(g.mstar(0), -22.62) and np.isclose(g.phistar(0), 0.0035))
    check("M*(z=3) - M*(0) = a ln 4", np.isclose(g.mstar(3) - g.mstar(0), -0.49 * np.log(4)))
    check("phi*(z=3)/phi*(0) = 4^b", np.isclose(g.phistar(3) / g.phistar(0), 4 ** -0.70))

    print("4. template has unit area")
    for p in ((2, 0.3, 1.5), (1.2, 0.05, 0.9)):
        check(str(p), np.isclose(quad(template, 0, np.inf, args=p)[0], 1, rtol=1e-6))

    print("5. exact recovery from a noise-free template truncated at z=0.8")
    truth = dict(alpha=1.8, zc=0.35, beta=1.4)
    zg = (np.arange(40) + 0.5) * DZ
    t = dict(z=zg, density=template_on_grid(zg, **truth), sigma=None, zmed=0)
    got = fit_slice(t)["par"]
    check("alpha, zc, beta", all(np.isclose(got[k], truth[k], rtol=1e-3) for k in truth),
          {k: round(float(v), 4) for k, v in got.items()})
    tail = quad(template, 0.8, np.inf, args=tuple(truth.values()))[0]
    print(f"     ({100 * tail:.0f}% of this n(z) lies beyond the truncation)")

    print("6. recovery from 200 noisy truncated catalogues (pull = (fit-true)/err)")
    rng = np.random.default_rng(1)
    pulls = {k: [] for k in truth}
    for _ in range(200):
        a, zc, b = truth.values()
        z = zc * rng.gamma((a + 1) / b, size=30000) ** (1 / b)
        t = targets_from_catalogue(z, np.full(z.size, 18.0), Z_MOCK_MAX,
                                   edges=np.array([17.5, 18.5]), verbose=False)
        r = fit_slice(next(iter(t.values())))
        for k in truth:
            pulls[k].append((r["par"][k] - truth[k]) / r["err"][k])
    for k, v in pulls.items():
        v = np.array(v)
        # mean ~0 => unbiased; std <~1 => quoted errors are honest/conservative
        check(k, abs(v.mean()) < 0.3 and v.std() < 1.3,
              f"mean pull {v.mean():+.2f}, std {v.std():.2f}")
    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
    return ok


# ================================ main ================================
if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if self_test() else 1)

    sources = {"lf_jl_gama": targets_from_model(SchechterNzModel(),
                                                name=LABELS["lf_jl_gama"]),
               "lf_aasdh_gama": targets_from_model(SchechterNzModel(**AASDH_GAMA_LF),
                                                   name=LABELS["lf_aasdh_gama"]),
               "lf_fdf": targets_from_model(GabaschNzModel(case=FDF_CASE),
                                            name=LABELS["lf_fdf"])}
    for name, loader, zmax, mlim in (
            ("mock", lambda: load_sharks_mock(SHARKS_PATH), Z_MOCK_MAX, MAGLIM),
            ("magneticum", lambda: load_magneticum(MAGN_PATH), Z_MAGN_MAX, MAG_EDGES[-1]),
            ("photoz", lambda: load_waves_photoz(PHOTOZ_PATH, PHOTOM_PATH, STARGAL_PATH),
             Z_PHOTOZ_MAX, MAGLIM)):
        try:
            z, mag = loader()
        except (FileNotFoundError, OSError) as e:
            print(f"{name}: not loaded ({e})")
            continue
        print(f"Building {name} n(z):")
        sources[name] = targets_from_catalogue(z, mag, zmax, maglim=mlim)

    to_fit = [s for s in (FIT_SOURCES or sources) if s in sources]
    all_res = {}
    for src in to_fit:
        pin = {"16-17.5", "17.5-18.5", "18.5-19.5"} if src == "mock" else ()
        all_res[src] = fit_all(sources[src], pin_zc=pin)
        print_results(all_res[src], src)
    for src in to_fit:
        plot_fits(all_res, sources, src, z_plot=Z_PLOT, fname=f"nz_fits_{src}.png")
    plot_summary(all_res, sources, z_plot=Z_PLOT, fname="nz_summary.png")