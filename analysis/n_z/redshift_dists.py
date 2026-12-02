import numpy as np
import mpmath
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import gamma, erf
from astropy.cosmology import LambdaCDM
from astropy import units as u
import matplotlib.pyplot as plt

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


def fmt_mag(m):
    """
    Format a magnitude edge for labels/titles: 16 -> '16', 17.5 -> '17.5',
    21.25 -> '21.25'. Using '{:.0f}' here silently rounds non-integer edges
    (17.5 -> '18', 21.25 -> '21'), which mislabels every slice boundary.
    """
    return f"{float(m):g}"


def find_adaptive_zmax(model, mlo, mhi, tol=1e-4, z_start=0.2, growth=1.5, cap=2.0, n_probe=1000):
    """
    Find the SMALLEST z_max (starting from z_start, growing by `growth`
    each step) such that the mass beyond 0.9*z_max is a negligible
    fraction (tol) of the slice's total predicted mass -- i.e. find the
    grid extent that actually CONTAINS the distribution, without
    assuming any particular slice needs a wide range. z_start is
    intentionally small (0.2) so narrow, bright-slice distributions
    settle on a correspondingly small z_max (better peak resolution for
    a fixed n_points) rather than always growing outward from a
    z_start=1.0 floor regardless of whether that slice needed it.
    """
    z_max = z_start
    for _ in range(40):
        z_probe = np.linspace(1e-4, z_max, n_probe)
        dNdz = model.predict_dNdz_slice(z_probe, mlo, mhi, area_deg2=1.0)
        total = np.trapezoid(dNdz, z_probe)
        if total <= 0:
            z_max *= growth
            continue
        tail_mass = np.trapezoid(
            dNdz[z_probe >= 0.9 * z_max], z_probe[z_probe >= 0.9 * z_max]
        )
        if tail_mass / total < tol or z_max >= cap:
            return min(z_max, cap)
        z_max *= growth
    return z_max


# =====================================================================
# SHARKS mock loading (WAVES-Deep-sized region, complete to z = 0.8)
# =====================================================================
WD = (339.0, 351.0, -35.0, -30.0)   # (ra_min, ra_max, dec_min, dec_max) deg


def survey_area_deg2(ra_min, ra_max, dec_min, dec_max):
    """Exact spherical area of an RA/Dec rectangle, in deg^2."""
    dra = np.deg2rad(ra_max - ra_min)
    area_sr = dra * (np.sin(np.deg2rad(dec_max)) - np.sin(np.deg2rad(dec_min)))
    return area_sr * (180.0 / np.pi) ** 2


def apply_selection(df, region):
    df = df.copy()
    df['mass_stellar_total'] = np.log10(df['mass_stellar_total'])

    mask = (df['mass_stellar_total'] > 8) & (df['mag_Z_VISTA'] > -99)

    if region == 'wide':
        mask = mask & (df['mag_Z_VISTA'] < 21.1) & (df['redshift_observed'] < 0.2)
    elif region == 'deep':
        mask = (
            mask
            & (df['mag_Z_VISTA'] < 21.25)
            & (df['dec'] > WD[2]) & (df['dec'] < WD[3])
            & (df['ra'] > WD[0]) & (df['ra'] < WD[1])
            & (df['redshift_observed'] < 0.8)
        )
    else:
        raise ValueError(f"Unknown region '{region}', must be 'wide' or 'deep'")
    df = df.loc[mask].reset_index(drop=True)
    print(f"  Applied SHARKS selection for region '{region}': {mask.sum()} galaxies remain.")
    print(f"Median redshift of the selected sample: {df['redshift_observed'].median():.3f}")
    return df


def load_sharks_mock(parquet_path, region="deep"):
    """
    Load the SHARKS lightcone mock and apply the WAVES selection.
    NOTE: the 'deep' region is complete only to z = 0.8 and Z < 21.25,
    over the WD footprint (~50.6 deg^2) -- comparisons against the
    forward model must respect both limits.
    """
    cols = ['ra', 'dec', 'redshift_cosmological', 'redshift_observed',
            'mass_stellar_total', 'mag_Z_VISTA']
    df = pd.read_parquet(parquet_path, columns=cols)
    return apply_selection(df, region)


def load_waves_n_photoz(photoz_filepath, photom_filepath, stargal_filepath):
    """
    Load WAVES-N photometry and photo-zs, and merge in the star/galaxy
    separation flags from the stargal catalogue.
    """
    df_photoz = pd.read_parquet(photoz_filepath)
    df_photom = pd.read_parquet(photom_filepath)
    df_stargal = pd.read_parquet(stargal_filepath)

    # merge in the star/galaxy separation flags
    df = df_photoz.merge(df_stargal[["TARGETID", "stargal_flag"]], on="TARGETID", how="left")
    df = df.merge(df_photom[["TARGETID", "Z", "Z_1", "Z_2"]], on="TARGETID", how="left")
    return df


# =====================================================================
# 1b. WAVES-N photometric-redshift catalogue
# =====================================================================
# Effective (unmasked) sky area of the WAVES-N photo-z sample, deg^2.
# There is no way to infer this from the catalogue rows themselves --
# the bounding box overestimates it by however much of the footprint is
# masked out. Set it from your mask/coverage map. It ONLY affects
# absolute counts (slice_totals and the deg^-2 axis of the comparison
# plots); every fitted SHAPE parameter is area-independent.
WAVES_N_AREA_DEG2 = 499.5


def bbox_area_deg2(ra, dec):
    """
    Crude footprint area from the RA/Dec bounding box of a catalogue.
    OVERESTIMATES the effective area (it counts masked regions, chip
    gaps and the corners of a non-rectangular footprint as survey);
    only used as a loud fallback when WAVES_N_AREA_DEG2 is unset.
    """
    ra = np.asarray(ra, float)
    dec = np.asarray(dec, float)
    return survey_area_deg2(np.nanmin(ra), np.nanmax(ra),
                            np.nanmin(dec), np.nanmax(dec))


def load_waves_photoz(
    photoz_path,
    photom_path,
    stargal_path=None,
    mag_limits=None,
    photom_cols=("uberID", "RAmax", "Decmax", "mag_gt", "mag_it",
                 "mag_Zt", "mag_Yt", "g-i"),
    stargal_cols=("uberID", "stargal", "is_star", "TYPE", "R50"),
    stargal_keep=("galaxy",),
    verbose=True,
):
    """
    Load the WAVES-N photo-z catalogue, apply the standard quality
    masks, merge it onto the reduced WAVES-N photometry, and apply the
    star/galaxy separation from a separate stargal catalogue.

    Returns one row per clean galaxy with columns:
        uberID, RAmax, Decmax, mag_gt/it/Zt/Yt, g-i,
        photoZ (= zphot_invar), photoZ_err (= zphot_err),
        P020_comb, P080_comb, stargal (+ is_star/TYPE/R50 if present)

    Parameters
    ----------
    stargal_path : str or None
        Parquet with the star/galaxy separation, keyed on uberID, with
        a string 'stargal' column ('galaxy'/'star'/'ambiguous'). Only
        rows whose stargal is in `stargal_keep` survive, via an INNER
        join -- so objects absent from the stargal catalogue are
        dropped, not silently kept as galaxies.

        NOTE: this is now the ONLY classification-based star rejection.
        The photo-z table's own `class == 'star'` cut has been removed
        (the 'artefact' cut is kept), and the default
        stargal_keep=('galaxy',) also discards 'ambiguous' objects.
        Pass stargal_keep=('galaxy', 'ambiguous') if you want those
        back. The pixel-level `starmask` flag is unrelated and still
        applied -- it masks regions around bright stars, not
        misclassified objects.

    mag_limits : dict or None
        Column -> faint limit, applied to the PHOTOMETRY table. Default
        {'mag_Zt': 21.25}, i.e. a Z-only cut that matches the SHARKS
        mock selection (mag_Z_VISTA < 21.25), so the two n(z) are
        directly comparable.

        Your original snippet cut on four bands simultaneously
        (Zt, Yt, it, gt all < 21.25). That is a strictly BRIGHTER and
        colour-dependent selection -- it preferentially removes red /
        high-z galaxies that are faint in g -- so its n(z) is not the
        n(z) of a Z < 21.25 sample and should not be overlaid on the
        mock without saying so. Pass
        mag_limits={'mag_Zt': 21.25, 'mag_Yt': 21.25,
                    'mag_it': 21.25, 'mag_gt': 21.25}
        if you deliberately want that selection.

    Notes
    -----
    * Check that mag_Zt is on the same photometric system (AB vs Vega,
      total vs aperture) as the mock's mag_Z_VISTA before comparing
      magnitude slices; an offset of a few tenths shifts every slice.
    * The stargal cut removes stars from the DATA but not from the
      MOCK, whose selection has no equivalent contaminant. If the
      separation is imperfect at the faint end, the residual stellar
      contamination lands in the faintest slices and shows up as an
      excess at low z in the photo-z n(z).
    * P020_comb / P080_comb are the WAVES combined probabilities of
      lying below z = 0.2 / z = 0.8 used for target selection. They are
      carried through but NOT applied here -- confirm their exact
      definition in the catalogue documentation before using them as
      cuts or weights.
    """
    if mag_limits is None:
        mag_limits = {"mag_Zt": 21.25}

    pz_read = ['uberID', 'P020_comb', 'P080_comb', 'zphot_invar', 'zphot_err',
               'starmask', 'ghostmask', 'mask', 'class', 'duplicate']
    pz_keep = ['uberID', 'P020_comb', 'P080_comb', 'zphot_invar', 'zphot_err']

    pz = pd.read_parquet(photoz_path, columns=pz_read)
    n_raw = len(pz)

    # NOTE: no `class != 'star'` term -- star rejection is now done by
    # the stargal catalogue below. The artefact cut is kept.
    clean = (
        (pz['mask'] == 0)
        & (pz['starmask'] == 0)
        & (pz['ghostmask'] == 0)
        & (pz['class'] != 'artefact')
        & (pz['duplicate'] == 0)
    )
    pz = pz.loc[clean, pz_keep].copy()
    pz.rename(columns={'zphot_invar': 'photoZ', 'zphot_err': 'photoZ_err'},
              inplace=True)

    phot = pd.read_parquet(photom_path)
    keep = [c for c in photom_cols if c in phot.columns]
    missing = set(photom_cols) - set(keep)
    if missing and verbose:
        print(f"  NOTE: photometry table has no {sorted(missing)}; skipping.")
    phot = phot[keep].copy()

    n_phot_raw = len(phot)
    for col, lim in mag_limits.items():
        if col not in phot.columns:
            raise KeyError(f"mag_limits refers to '{col}', which is not in "
                           f"the photometry table ({sorted(phot.columns)}).")
        phot = phot[phot[col] < lim]

    # --- star/galaxy separation -----------------------------------
    sg = None
    if stargal_path is not None:
        sg = pd.read_parquet(stargal_path)
        if 'stargal' not in sg.columns:
            raise KeyError(f"stargal catalogue has no 'stargal' column "
                           f"({sorted(sg.columns)}).")
        sg = sg[[c for c in stargal_cols if c in sg.columns]].copy()
        n_sg_raw = len(sg)
        # normalise case/whitespace so 'Galaxy' / 'galaxy ' still match
        cls = sg['stargal'].astype(str).str.strip().str.lower()
        wanted = {s.lower() for s in stargal_keep}
        if verbose:
            counts = cls.value_counts().to_dict()
            print(f"  stargal catalogue: {n_sg_raw} rows, classes {counts}")
        sg = sg.loc[cls.isin(wanted)].copy()
        n_dup = int(sg['uberID'].duplicated().sum())
        if n_dup and verbose:
            print(f"  WARNING: {n_dup} duplicate uberIDs in the stargal "
                  f"catalogue; these will duplicate rows in the merge.")
    elif verbose:
        print("  WARNING: no stargal_path given -- the `class == 'star'` cut "
              "has been removed from the quality mask, so NOTHING is "
              "rejecting stars from this sample.")

    # Merge key: cast EVERY side, not just one. The photo-z table stores
    # uberID as a wide/string type in some releases; casting only one
    # side leaves an int64-vs-object merge that silently matches nothing.
    for frame in ([pz, phot] + ([sg] if sg is not None else [])):
        frame['uberID'] = frame['uberID'].astype('int64')

    # Inner joins throughout: a photo-z row with no photometry has no
    # magnitude and so cannot enter any magnitude slice, and a row with
    # no stargal entry is unclassified rather than confirmed-galaxy.
    df = phot.merge(pz, on='uberID', how='inner')
    n_pre_sg = len(df)
    if sg is not None:
        df = df.merge(sg, on='uberID', how='inner')
    df = df.reset_index(drop=True)

    if verbose:
        cut = ", ".join(f"{c} < {fmt_mag(v)}" for c, v in mag_limits.items())
        print(f"  photo-z catalogue: {n_raw} rows -> {len(pz)} after quality "
              f"masks (mask/starmask/ghostmask/artefact/duplicate)")
        print(f"  photometry:        {n_phot_raw} rows -> {len(phot)} after {cut}")
        print(f"  photo-z x photom:  {n_pre_sg} galaxies")
        if sg is not None:
            keep_txt = "/".join(stargal_keep)
            print(f"  stargal cut:       {n_pre_sg} -> {len(df)} after "
                  f"stargal in ({keep_txt})  "
                  f"[{100 * (1 - len(df) / max(n_pre_sg, 1)):.2f}% removed]")
        print(f"  merged sample:     {len(df)} galaxies with photo-z + photometry")
        bad = (~np.isfinite(df['photoZ'])).sum()
        if bad:
            print(f"  ({bad} merged rows have a non-finite photoZ; these are "
                  f"dropped when the n(z) histograms are built.)")
    return df

# =====================================================================
# 1. Forward model: evolving Schechter LF -> predicted dN/dz
# =====================================================================
class SchechterNzModel:
    """
    Forward-models dN/dz for a flux-limited sample from an evolving
    Schechter luminosity function.

    Provides both the cumulative flux-limited prediction (all galaxies
    brighter than a single apparent-magnitude limit) and the sliced
    prediction (galaxies within an apparent-magnitude range), the
    latter being what's needed to build synthetic n(z | m) histograms
    analogous to real catalogue data.
    alpha              -1.1734 +/- 0.0208
    log10 Phi*_0       -2.4298 +/- 0.0362
    M*_0              -21.6853 +/- 0.0663
    P                  -0.8634 +/- 0.1222
    Q                   0.4926 +/- 0.0769

    # # Notes
    # alpha, log10(Phi*_0), M*_0, P, Q  (value, 1-sigma error)
-1.173420276974463494e+00 2.084983657906482393e-02
-2.429793164092698632e+00 3.616253502919181823e-02
-2.168530902676027949e+01 6.632645522323217524e-02
-8.633745029160189155e-01 1.222252070847264782e-01
4.926013902581300452e-01 7.687528466431628460e-02

    """

    def __init__(
        self,
        H0=100.0, Om0=0.3, Ode0=0.7,
        Mstar0= -2.168530902676027949e+01, #-21.814943193345457,
        alpha= -1.173420276974463494e+00, #-1.3166859304357672,
        phistar0=10**-2.429793164092698632e+00, #0.004938332759020672,   # Mpc^-3 mag^-1 (h=1)
        P=-8.633745029160189155e-01, #1.625,       # density evolution
        Q=4.926013902581300452e-01, #-0.07875,    # luminosity evolution
        Mmin=-24.25, Mmax=-13.5,          # valid abs-mag range of the LF fit
        zfit_max=0.5,                      # valid redshift range of the LF fit
        freeze_evolution=True,             # freeze M*(z), phi*(z) beyond freeze_z
        freeze_z=None,                     # redshift the freeze kicks in (default: zfit_max)
        freeze_width=0.04,                 # softening scale of that freeze, in z
        clip_bright_end=False,             # clamp M_lim at Mmin (creates a high-z floor)
        kcorr=None,
    ):
        self.cosmo = LambdaCDM(H0=H0, Om0=Om0, Ode0=Ode0)
        self.Mstar0 = Mstar0
        self.alpha = alpha
        self.phistar0 = phistar0
        self.P = P
        self.Q = Q
        self.Mmin = Mmin
        self.Mmax = Mmax
        self.zfit_max = zfit_max
        # If True, the P/Q evolution saturates near zfit_max: beyond the
        # LF's fitted redshift range the Schechter parameters are held
        # at (essentially) their zfit_max values instead of being
        # exponentially extrapolated (phi* alone would otherwise grow
        # by x4.5 at z=1 and x20 at z=2 with P=1.625, manufacturing
        # high-z tails in the faint slices).
        self.freeze_evolution = freeze_evolution
        # Redshift at which the evolution saturates. Defaults to zfit_max
        # (the LF fit's own redshift limit), but is a SEPARATE knob so the
        # freeze can be moved without also redefining what counts as the
        # fit's valid range -- e.g. freeze_z=0.5 to pin it at 0.5 while
        # leaving zfit_max alone, or freeze_z=0.8 to let the measured P/Q
        # evolution run further before saturating.
        self.freeze_z = float(zfit_max if freeze_z is None else freeze_z)
        # The freeze is applied with a SMOOTH (C^1) saturating function
        # rather than a hard min(z, freeze_z). A hard min switches off
        # the phi* growth discontinuously in dz, which puts a corner --
        # a sharp spike/kink -- into dN/dz at exactly z = freeze_z. In
        # the faint slices the distribution peaks near z ~ 0.5, so that
        # corner lands on the peak and is then baked into the fitted
        # (alpha, zc, beta). freeze_width sets how many units of z the
        # turn-off is spread over; ~0.04 keeps the bias in phi* below
        # a few per cent while removing the discontinuity entirely.
        self.freeze_width = freeze_width
        # Clipping M_lim at the bright end (Mmin) does NOT switch the
        # LF off there -- it FREEZES the integrand at n(<Mmin), a small
        # but non-zero constant. Multiplied by a monotonically growing
        # dV/dz that produces a spurious, slowly RISING plateau at high
        # z (~0.1 deg^-2 per unit z beyond z ~ 1.4) instead of a decay
        # to zero. The Schechter integral converges by itself at the
        # bright end, so by default no bright-end clip is applied; the
        # faint-end clip at Mmax is kept (it prevents extrapolating the
        # faint-end slope below the LF's fitted limit).
        self.clip_bright_end = clip_bright_end
        # Approximate population-mean VISTA Z-band K(z) by default
        # (see make_polynomial_kcorr); swap in a kcorrect-derived
        # polynomial fit from WAVES photometry via the kcorr= kwarg.
        self.kcorr = kcorr if kcorr is not None else self.make_polynomial_kcorr()

    # -----------------------------------------------------------
    # K-corrections
    # -----------------------------------------------------------
    @staticmethod
    def make_polynomial_kcorr(
        coeffs=(9.383269687592421526e-01,
                -1.719040623067375151e+00,
                1.187697749753767740e+00,
                -2.553434795905551447e-01,
                -1.787920377487886917e-02),
        z0=0.1,
    ):
        """
        Build K(z) from a GAMA-style polynomial fit in (z - z0):

            K(z) = numpy.polyval(coeffs, z - z0)

        coeffs are highest-order first (quartic by default), matching the
        convention used throughout the DEVILS kcorrect pipeline (see
        fit_population_kz / evaluate_poly_kz in
        devils_vista_z_kcorrect.py) and the GAMA kCorrections DMU.

        The default coefficients are the actual fitted median
        K_VISTA_Z(z) derived from the DEVILS spec-z sample (real VISTA Z
        photometry as an input band, kcorrect NMF templates, fit to
        galaxies with zBest across the DEVILS equatorial fields) -- NOT a
        placeholder. K(0) is not exactly zero by construction (it comes
        out to ~0.02 mag here); that's the residual of the low-order
        polynomial fit to the population median, not a bug. Valid
        strictly over the redshift range actually spanned by the DEVILS
        spec-z sample used to derive it -- check the data density in
        vista_z_kcorrection.png before trusting it far outside ~0-1.5.
        """
        coeffs = np.asarray(coeffs, dtype=float)

        def kcorr(z):
            z = np.asarray(z, dtype=float)
            out = np.polyval(coeffs, z - z0)
            #return out if out.ndim else float(out)
            #return np.zeros_like(z, dtype=float) if out.ndim else float(out)

        return kcorr

    # -----------------------------------------------------------
    def effective_z(self, z):
        """
        Redshift at which the evolution terms are evaluated.

        freeze_evolution=False -> z_eff = z (straight extrapolation).
        freeze_evolution=True  -> z_eff is a SMOOTH approximation to
        min(z, zf), where zf = freeze_z:

            z_eff = zf - w * log(1 + exp((zf - z) / w))

        which equals z to O(exp(-(zf-z)/w)) for z << zf, tends to zf for
        z >> zf, and -- unlike min() -- has a continuous first derivative
        everywhere. w = freeze_width; the w -> 0 limit recovers the old
        hard min() (and its corner at z = zf).
        """
        z = np.asarray(z, dtype=float)
        if not self.freeze_evolution:
            return z
        zf, w = self.freeze_z, self.freeze_width
        if w <= 0:
            return np.minimum(z, zf)
        # logaddexp(0, x) = log(1 + e^x), overflow-safe
        return zf - w * np.logaddexp(0.0, (zf - z) / w)

    def schechter_params(self, z):
        """
        Evolve M*, phi* to redshift z. alpha held fixed.
        Evolution is evaluated at effective_z(z) (see above).
        """
        z_eff = float(self.effective_z(z))
        Mstar = self.Mstar0 - self.Q * z_eff
        phistar = self.phistar0 * 10 ** (0.4 * self.P * z_eff)
        return Mstar, phistar, self.alpha

    def n_brighter_than(self, Mlim, z):
        """
        Number density (Mpc^-3) of galaxies with M < Mlim at redshift z,
        via the unnormalized upper incomplete gamma function (mpmath
        supports the negative, non-integer order alpha+1 that scipy
        cannot).
        """
        Mstar, phistar, a = self.schechter_params(z)
        x = 10 ** (0.4 * (Mstar - Mlim))
        if x <= 0:
            x = 1e-8  # avoid divergence as x -> 0 for alpha+1 <= 0
        val = mpmath.gammainc(a + 1, x, mpmath.inf)
        return phistar * float(val)

    # -----------------------------------------------------------
    def distance_modulus(self, z):
        d_L = self.cosmo.luminosity_distance(z).to(u.Mpc).value
        return 5 * np.log10(d_L) + 25

    def Mlim_of_z(self, z, Zlim):
        """M_lim(z) = Zlim - DM(z) - K(z). Q-evolution is NOT re-applied
        here since it's already folded into schechter_params via M*(z)."""
        return Zlim - self.distance_modulus(z) - self.kcorr(z)

    def _clipped_Mlim(self, z, Zlim):
        """Apply the LF's validity limits to M_lim(z). The faint end is
        always clamped at Mmax; the bright end is only clamped if
        clip_bright_end=True (off by default, see __init__)."""
        Ml = self.Mlim_of_z(z, Zlim)
        if self.clip_bright_end:
            return float(np.clip(Ml, self.Mmin, self.Mmax))
        return float(min(Ml, self.Mmax))

    def dVdz_per_sr(self, z):
        return self.cosmo.differential_comoving_volume(z).to(u.Mpc**3 / u.sr).value

    # -----------------------------------------------------------
    def predict_dNdz(self, z_array, Zlim, area_deg2):
        """dN/dz for all galaxies brighter than a single flux limit Zlim."""
        area_sr = area_deg2 * (np.pi / 180.0) ** 2
        dNdz = np.zeros_like(np.asarray(z_array, dtype=float))
        for i, z in enumerate(z_array):
            if z <= 0:
                continue
            Ml = self._clipped_Mlim(z, Zlim)
            n_z = self.n_brighter_than(Ml, z)
            dV = self.dVdz_per_sr(z) * area_sr
            dNdz[i] = n_z * dV
        return dNdz

    def predict_dNdz_slice(self, z_array, mag_lo, mag_hi, area_deg2):
        """
        dN/dz for galaxies with apparent magnitude in [mag_lo, mag_hi):
        the difference of two cumulative flux-limited predictions
        (fainter limit minus brighter limit).
        """
        dNdz_hi = self.predict_dNdz(z_array, mag_hi, area_deg2)
        dNdz_lo = self.predict_dNdz(z_array, mag_lo, area_deg2)
        return np.clip(dNdz_hi - dNdz_lo, 0.0, None)

    # -----------------------------------------------------------
    def plot_flux_limited(self, z_grid, samples, filename="predicted_Nz.png", dpi=150):
        """
        samples: list of (Zlim, area_deg2, label) tuples, e.g.
        [(21.1, 1200.0, "WAVES-Wide"), (21.25, 65.0, "WAVES-Deep")]
        """
        fig, ax = plt.subplots(figsize=(7, 5))
        for Zlim, area, label in samples:
            dNdz = self.predict_dNdz(z_grid, Zlim, area)
            ax.plot(z_grid, dNdz, label=f"{label} (Z<{fmt_mag(Zlim)})")
        ax.set_xlabel("z")
        ax.set_ylabel("dN/dz")
        ax.legend()
        ax.set_title("Predicted N(z) from evolving Schechter LF")
        fig.tight_layout()
        fig.savefig(plot_path(filename), dpi=dpi)
        print(f"Saved plot to {filename}")


# =====================================================================
# 2. Shared histogram helpers (mock / photo-z routes)
# =====================================================================
def hist_per_deg2(df, mlo, mhi, bins, z_col, mag_col, area_deg2):
    """Absolute dN/dz [deg^-2] histogram of one magnitude slice, + Poisson error."""
    m = df[mag_col].to_numpy()
    z = df[z_col].to_numpy()
    sel = (m >= mlo) & (m < mhi) & np.isfinite(z)
    counts, _ = np.histogram(z[sel], bins=bins)
    widths = np.diff(bins)
    return counts / (widths * area_deg2), np.sqrt(counts) / (widths * area_deg2)


def stack_gaussian_pdfs(z, zerr, bins, weights=None, chunk=50000):
    """
    Stack per-object Gaussian N(photoZ, photoZ_err) 'PDFs' into bins,
    integrating each Gaussian exactly over each bin (erf differences)
    rather than sampling it at bin centres.

    Returns (W, W2): the summed weight per bin and the summed SQUARED
    weight per bin (the latter gives the effective-N error,
    sigma_bin = sqrt(W2), which reduces to sqrt(N) for delta functions).

    CAVEAT -- read before using this instead of the point estimates.
    A stack of per-object POSTERIORS estimates n(z); a stack of
    Gaussians centred on point estimates does NOT. The point estimates
    are already scattered about the truth by roughly photoZ_err, so
    convolving them with a kernel of that same width broadens n(z) by
    ~sqrt(2) x the photo-z scatter instead of deconvolving it. Use this
    as an upper bound on how much photo-z smoothing can widen a slice,
    or replace it with the real per-object PDFs / a proper
    deconvolution (e.g. Lima et al. weighting, or a spec-z calibration
    sample) if you need an unbiased n(z).
    """
    z = np.asarray(z, float)
    zerr = np.asarray(zerr, float)
    edges = np.asarray(bins, float)
    if weights is None:
        weights = np.ones_like(z)
    W = np.zeros(edges.size - 1)
    W2 = np.zeros(edges.size - 1)
    root2 = np.sqrt(2.0)
    for i0 in range(0, z.size, chunk):
        zz = z[i0:i0 + chunk][:, None]
        ee = zerr[i0:i0 + chunk][:, None]
        ww = weights[i0:i0 + chunk][:, None]
        cdf = 0.5 * (1.0 + erf((edges[None, :] - zz) / (root2 * ee)))
        w = ww * np.diff(cdf, axis=1)
        W += w.sum(axis=0)
        W2 += (w ** 2).sum(axis=0)
    return W, W2


def weighted_median(values, weights):
    """Median of `values` under non-negative `weights`."""
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    order = np.argsort(values)
    v, w = values[order], weights[order]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float(np.median(values))
    return float(np.interp(0.5 * c[-1], c, v))


def compare_slice_stats(mag_edges, mock=None, mock_area_deg2=None,
                        photoz=None, photoz_area_deg2=None, z_max=0.8,
                        mock_z_col="redshift_observed", mock_mag_col="mag_Z_VISTA",
                        pz_z_col="photoZ", pz_mag_col="mag_Zt"):
    """
    Print per-slice surface density [deg^-2] and median z for the mock
    and the photo-z sample over the SAME redshift range (z < z_max, the
    mock's completeness limit), so the two are actually comparable.

    A large counts mismatch here is a selection/photometry problem (mag
    system offset, masking, effective area) and will show up as an
    overall offset in the dN/dz plots; a median-z mismatch at matched
    counts is a redshift problem (photo-z bias, or the LF evolution).
    """
    if mock is not None and mock_area_deg2 is None:
        mock_area_deg2 = survey_area_deg2(*WD)
    if photoz is not None and photoz_area_deg2 is None:
        raise ValueError("photoz_area_deg2 is required for a counts comparison.")

    print(f"\nPer-slice comparison for z < {fmt_mag(z_max)}:")
    print(f"{'slice':>14} {'N/deg2 mock':>13} {'N/deg2 phot-z':>15} "
          f"{'ratio':>7} {'zmed mock':>10} {'zmed phot-z':>12}")
    for mlo, mhi in zip(mag_edges[:-1], mag_edges[1:]):
        row = [f"{GeneralNzFitter.slice_label(mlo, mhi):>14}"]
        stats = []
        for df, area, zc_, mc_ in ((mock, mock_area_deg2, mock_z_col, mock_mag_col),
                                   (photoz, photoz_area_deg2, pz_z_col, pz_mag_col)):
            if df is None:
                stats.append((np.nan, np.nan))
                continue
            m = df[mc_].to_numpy()
            z = df[zc_].to_numpy()
            sel = (m >= mlo) & (m < mhi) & np.isfinite(z) & (z < z_max)
            n = int(sel.sum())
            stats.append((n / area, float(np.median(z[sel])) if n else np.nan))
        (n_m, zm_m), (n_p, zm_p) = stats
        ratio = n_p / n_m if (n_m and np.isfinite(n_m) and n_m > 0) else np.nan
        row += [f"{n_m:13.1f}", f"{n_p:15.1f}", f"{ratio:7.2f}",
                f"{zm_m:10.4f}", f"{zm_p:12.4f}"]
        print(" ".join(row))


# =====================================================================
# 3. Generalized 4-parameter fit: A * z^alpha * exp[-(z/z_c)^beta]
# =====================================================================
class GeneralNzFitter:
    """
    Fits

        dN/dz(z) = A * z^alpha * exp[-(z / z_c)^beta]

    independently to EACH magnitude slice, with A, alpha, z_c, beta all
    free (4 parameters per slice, not shared/joint across slices). This
    is a strict generalization of Baugh & Efstathiou (1993)

    The per-slice target dN/dz can come from three sources:

      * GeneralNzFitter.from_model(model, ...) -- the evolving-Schechter
        forward model (smooth curves on adaptively sized z grids),
      * GeneralNzFitter.from_mock(mock_df, ...) -- direct n(z|m)
        histograms of the SHARKS deep mock, which is only complete to
        z = z_mock_max (0.8) and Z < mock_maglim (21.25), or
      * GeneralNzFitter.from_photoz(photoz_df, ...) -- direct n(z|m)
        histograms of the WAVES-N photometric redshifts (the real data;
        no z truncation, but the redshifts are smoothed and biased by
        the photo-z errors -- see that docstring).

    Truncation is handled inside .fit(): truncated slices are fitted
    with the template RENORMALISED over the truncated grid (see
    truncated_model_func), so the shape parameters are not biased by
    the missing tail, and the returned (alpha, zc, beta) still describe
    the full untruncated curve.
    """

    def __init__(self, mag_edges=None):
        self.mag_edges = (np.asarray(mag_edges, dtype=float)
                          if mag_edges is not None else np.arange(16, 23, 1, dtype=float))
        # midpoint of each slice: 0.5*(lo + hi). NOTE the parentheses --
        # `edges[:-1] + edges[1:]/2` is lo + hi/2, not the centre.
        self.mag_centres = 0.5 * (self.mag_edges[:-1] + self.mag_edges[1:])
        # widths are useful for unequal binning (these edges are not uniform)
        self.mag_widths = np.diff(self.mag_edges)

        self.hist_list = []          # normalized (unit-area) target dN/dz per slice
        self.hist_sigma = []         # per-slice 1-sigma on the density (None => unweighted)
        self.z_grids = []            # each slice gets ITS OWN z_grid (different extent)
        self.truncated = []          # per-slice: True if the grid TRUNCATES the
                                     # distribution (mock, z < z_mock_max) rather
                                     # than containing it (model, adaptive z_max)
        self.valid_slices = []       # list of (mlo, mhi) with data
        self.slice_totals = []       # total predicted counts per deg^2 per slice
        self.z_medians = []          # per-slice median z of the TARGET
                                     # distribution (over its grid/range);
                                     # anchor for fit(fix_zc='median')
        self.incomplete_slices = []  # per-slice: True if the slice straddles a
                                     # flux limit (None for the model route)
        self.results = []            # list of dicts: {A, alpha, zc, beta, perr, pcov}
        self.source = None           # 'model', 'mock' or 'photoz'

    @staticmethod
    def slice_label(mlo, mhi):
        """'20.5-21.25', not '20-21'."""
        return f"{fmt_mag(mlo)}-{fmt_mag(mhi)}"

    # -----------------------------------------------------------
    def _ingest(self, mlo, mhi, z_grid, density, sigma, truncated, total,
                z_median, incomplete=None):
        """Append one prepared slice; keeps every per-slice list in lockstep."""
        self.hist_list.append(np.asarray(density, float))
        self.hist_sigma.append(sigma)
        self.z_grids.append(np.asarray(z_grid, float))
        self.truncated.append(bool(truncated))
        self.valid_slices.append((mlo, mhi))
        self.slice_totals.append(float(total))
        self.z_medians.append(float(z_median))
        self.incomplete_slices.append(incomplete)

    @staticmethod
    def _density_sigma(pois, density, lss_frac, sigma_floor_frac):
        """Poisson + fractional LSS allowance + absolute floor, in quadrature."""
        return np.sqrt(pois ** 2
                       + (lss_frac * density) ** 2
                       + (sigma_floor_frac * density.max()) ** 2)

    # -----------------------------------------------------------
    @classmethod
    def from_model(cls, model, mag_edges=None, n_points=500, tail_tol=1e-2):
        """
        Build target dN/dz shapes per magnitude slice from a
        SchechterNzModel, with each slice's z_grid adaptively widened
        (via find_adaptive_zmax) until it captures >= (1 - tail_tol) of
        that slice's predicted mass, rather than sharing one fixed
        range across all slices.
        """
        obj = cls(mag_edges=mag_edges)
        obj.source = 'model'

        for mlo, mhi in zip(obj.mag_edges[:-1], obj.mag_edges[1:]):
            z_max = find_adaptive_zmax(model, mlo, mhi, tol=tail_tol)
            z_grid = np.linspace(1e-4, z_max, n_points)
            dNdz = model.predict_dNdz_slice(z_grid, mlo, mhi, area_deg2=1.0)
            total = np.trapezoid(dNdz, z_grid)
            if total <= 0:
                continue

            cdf = np.concatenate([[0.0], np.cumsum(
                0.5 * (dNdz[1:] + dNdz[:-1]) * np.diff(z_grid))])
            obj._ingest(
                mlo, mhi, z_grid,
                density=dNdz / total,      # normalize to unit area
                sigma=None,                # smooth model curve: unweighted
                truncated=False,           # adaptive grid CONTAINS the mass
                total=total,               # counts deg^-2 in the slice
                z_median=float(np.interp(0.5 * cdf[-1], cdf, z_grid)),
                incomplete=None,
            )

        # Slices extending past model.zfit_max are expected and fine: the
        # evolution is smoothly frozen there rather than extrapolated, so
        # no per-slice extrapolation warning is emitted.
        return obj

    # -----------------------------------------------------------
    @classmethod
    def from_mock(cls, mock_df, mag_edges=None, z_mock_max=0.8,
                  mock_maglim=21.25, dz=0.02, area_deg2=None,
                  z_col="redshift_observed", mag_col="mag_Z_VISTA",
                  min_count=200, allow_incomplete=False,
                  lss_frac=0.05, sigma_floor_frac=0.01, verbose=True):
        """
        Build the per-slice target dN/dz DIRECTLY from the SHARKS mock's
        n(z|m) histograms, instead of from the LF forward model -- the
        empirical switch for everything downstream (.fit(), .summary(),
        .plot(), .be_params_dict()).

        The mock's two completeness limits are handled explicitly:

        * z truncation (z_mock_max = 0.8): histograms are built on
          bins spanning [0, z_mock_max] only, each slice is FLAGGED as
          truncated, and .fit() then fits the template renormalised over
          that truncated range (truncated_model_func). This matters most
          for the faint slices, whose true N(z) has real mass beyond
          0.8: unit-normalising the histogram over [0, 0.8] while
          normalising the model over [0, inf) would otherwise bias
          (alpha, zc, beta) low/narrow. With the truncated-renormalised
          fit, the shape information inside [0, 0.8] constrains the
          parameters and the analytic form supplies the tail -- i.e.
          the z > 0.8 behaviour of the returned curve is an
          EXTRAPOLATION of the fitted form, not data. For the faintest
          usable slices, treat it accordingly.

        * flux limit (mock_maglim = 21.25): slices entirely fainter
          than the limit have no mock galaxies and are skipped; slices
          STRADDLING the limit (mlo < maglim < mhi) only contain the
          m < maglim part of the slice, so their n(z) is that of a
          brighter effective selection -- skipped by default, fitted
          (with a printed warning and an 'incomplete' flag in the
          results) if allow_incomplete=True.

        Fitting is inverse-variance weighted with Poisson errors on the
        bin counts (sigma = sqrt(max(N,1)) propagated to the density),
        unlike the unweighted model route -- histograms have genuinely
        heteroscedastic noise, so the tails aren't drowned out by the
        peak the way the .fit() docstring caveats describe for the
        model curves.

        Parameters
        ----------
        mock_df : DataFrame
            Output of load_sharks_mock (already selection-cut).
        z_mock_max, mock_maglim : float
            Completeness limits of the mock (redshift, apparent mag).
        dz : float
            Histogram bin width in z.
        area_deg2 : float or None
            Mock footprint area; default the exact WD area (~50.6 deg^2).
            Only used for slice_totals (absolute counts deg^-2); the
            fitted shapes are area-independent. NOTE that slice_totals
            here counts only z < z_mock_max galaxies, so for the faint
            slices it UNDERCOUNTS the full slice; the absolute
            normalisation of the dashed template in plot_vs_mock /
            plot_paper is low by the missing tail fraction for those
            slices. (from_photoz stores the full slice count instead,
            since it is not z-truncated.)
        min_count : int
            Slices with fewer mock galaxies than this are skipped (too
            noisy to constrain 3 shape parameters).
        allow_incomplete : bool
            Fit straddling slices anyway (see above).
        lss_frac : float
            Fractional error added in quadrature to the Poisson term,
            per bin: sigma includes (lss_frac * density). A single
            ~50 deg^2 lightcone has large-scale-structure fluctuations
            in n(z) that pure sqrt(N) errors underestimate badly,
            especially in the well-populated bins; ~5% is a crude but
            serviceable per-bin cosmic-variance allowance. Set 0 to
            disable.
        sigma_floor_frac : float
            Absolute error floor, as a fraction of the slice's PEAK
            density, added in quadrature. This stops near-empty tail
            bins (whose Poisson sigma is tiny) from dominating the
            chi^2 and dragging the fit into the degenerate
            large-alpha / tiny-zc / small-beta valley of the template.
            Set 0 to disable.

        Returns
        -------
        GeneralNzFitter, ready for .fit().
        """
        obj = cls(mag_edges=mag_edges)
        obj.source = 'mock'
        if area_deg2 is None:
            area_deg2 = survey_area_deg2(*WD)

        bins = np.arange(0.0, z_mock_max + dz / 2, dz)
        centres = 0.5 * (bins[:-1] + bins[1:])

        mags = mock_df[mag_col].to_numpy()
        zs = mock_df[z_col].to_numpy()

        for mlo, mhi in zip(obj.mag_edges[:-1], obj.mag_edges[1:]):
            label = cls.slice_label(mlo, mhi)

            if mlo >= mock_maglim:
                if verbose:
                    print(f"  Skipping {label}: entirely fainter than the "
                          f"mock flux limit Z < {fmt_mag(mock_maglim)} "
                          f"(no mock galaxies).")
                continue
            incomplete = mhi > mock_maglim
            if incomplete and not allow_incomplete:
                if verbose:
                    print(f"  Skipping {label}: straddles the mock flux "
                          f"limit Z < {fmt_mag(mock_maglim)} (only the "
                          f"bright part of the slice is in the mock). "
                          f"Pass allow_incomplete=True to fit it anyway.")
                continue

            sel = (mags >= mlo) & (mags < mhi) & (zs < z_mock_max)
            z_vals = zs[sel]
            n_tot = z_vals.size
            if n_tot < min_count:
                if verbose:
                    print(f"  Skipping {label}: only {n_tot} mock galaxies "
                          f"(< min_count={min_count}).")
                continue

            counts, _ = np.histogram(z_vals, bins=bins)
            # unit-area density over the TRUNCATED range [0, z_mock_max]
            density = counts / (n_tot * dz)
            # Error model: Poisson + fractional LSS allowance + absolute
            # floor (fraction of the peak), in quadrature. See the
            # lss_frac / sigma_floor_frac docstring entries for why the
            # last two terms are essential on a single small lightcone.
            pois = np.sqrt(np.maximum(counts, 1)) / (n_tot * dz)
            sigma = obj._density_sigma(pois, density, lss_frac, sigma_floor_frac)

            if incomplete and verbose:
                print(f"  WARNING: fitting INCOMPLETE slice {label} "
                      f"(mock only contains Z < {fmt_mag(mock_maglim)}).")

            obj._ingest(mlo, mhi, centres.copy(), density, sigma,
                        truncated=True,               # grid TRUNCATES at z_mock_max
                        total=n_tot / area_deg2,      # counts deg^-2 (z<0.8!)
                        z_median=float(np.median(z_vals)),
                        incomplete=incomplete)
            if verbose:
                print(f"  Built mock n(z) for {label}: {n_tot} galaxies, "
                      f"{len(centres)} bins to z = {fmt_mag(z_mock_max)}.")

        if not obj.valid_slices:
            raise ValueError("No usable magnitude slices in the mock with "
                             "these edges/limits.")
        return obj

    # -----------------------------------------------------------
    @classmethod
    def from_photoz(cls, photoz_df, mag_edges=None, z_max=1.2, dz=0.02,
                    area_deg2=None, z_col="photoZ", zerr_col="photoZ_err",
                    mag_col="mag_Zt", maglim=21.25, min_count=200,
                    allow_incomplete=False, stack_pdfs=False,
                    weight_col=None, zerr_floor=0.005, tail_tol=1e-3,
                    lss_frac=0.05, sigma_floor_frac=0.01, verbose=True):
        """
        Build the per-slice target dN/dz from the WAVES-N PHOTOMETRIC
        REDSHIFTS -- the real-data counterpart of from_mock, and the
        third setting of the NZ_SOURCE switch. Everything downstream
        (.fit(), .summary(), .plot(), .be_params_dict(), .plot_paper())
        works identically.

        Two estimators of n(z|m):

        * point estimates (default): a plain histogram of photoZ. This
          is n_phot(z), the distribution of the ESTIMATES, which is the
          true n(z) convolved with the photo-z error kernel and shifted
          by whatever bias the photo-zs carry. It is broader than the
          truth (outlier islands, and the tails of the error
          distribution, migrate galaxies across the peak) and it
          typically carries template-driven spikes at particular z. If
          you are fitting these templates in order to model the
          clustering of a photometrically-selected sample, n_phot(z) is
          arguably the RIGHT thing to use -- it is the redshift
          distribution of the sample you actually correlate. If you
          want the underlying true n(z), it is not: deconvolve, or
          calibrate against spec-z.

        * stack_pdfs=True: stacks Gaussians N(photoZ, photoZ_err),
          integrated exactly over the bins. Read the caveat in
          stack_gaussian_pdfs -- this ADDS a second convolution by the
          error kernel rather than removing the first, so it should be
          treated as an upper bound on the photo-z broadening, not as a
          better n(z). It is useful mainly for testing how sensitive
          the fitted (alpha, zc, beta) are to that smoothing.

        Handling of the limits, by analogy with from_mock:

        * z_max: the histogram spans [0, z_max]. Unlike the mock there
          is no hard completeness limit in z, so z_max is a choice of
          grid, and the slice is only FLAGGED as truncated (and thus
          fitted with the renormalised template) when more than
          tail_tol of the slice's galaxies actually sit beyond it.
          Default z_max=1.2 comfortably contains a Z < 21.25 sample;
          raise it if the faint-slice histograms are still rising at
          the edge.
        * maglim: slices fainter than the catalogue's flux limit are
          skipped, straddling slices are skipped unless
          allow_incomplete=True, exactly as in from_mock.

        Parameters
        ----------
        photoz_df : DataFrame
            Output of load_waves_photoz (quality-masked, merged).
        area_deg2 : float or None
            Effective unmasked area of the photo-z sample, deg^2. Only
            affects slice_totals / the absolute deg^-2 plots. Falls
            back to WAVES_N_AREA_DEG2, and then (loudly) to the RA/Dec
            bounding box, which OVERESTIMATES the area.
        weight_col : str or None
            Optional per-object weight (e.g. a completeness or
            1/V_max weight). Applied to both estimators.
        zerr_floor : float
            Minimum photo-z error used in the stack, guarding against
            zero/NaN entries collapsing a galaxy to a delta function.
        lss_frac, sigma_floor_frac :
            As in from_mock, and MORE important here: with ~10^5-10^6
            real galaxies per slice the Poisson errors are tiny, so an
            unfloored fit is chasing photo-z systematics and template
            spikes at high significance and will report a hopeless
            chi^2/ndof. These two terms set the level at which you
            declare the template "good enough"; state whatever you use
            in the paper.

        Returns
        -------
        GeneralNzFitter, ready for .fit().
        """
        obj = cls(mag_edges=mag_edges)
        obj.source = 'photoz'

        if area_deg2 is None:
            area_deg2 = WAVES_N_AREA_DEG2
        if area_deg2 is None:
            ra_col = 'RAmax' if 'RAmax' in photoz_df.columns else None
            dec_col = 'Decmax' if 'Decmax' in photoz_df.columns else None
            if ra_col is None or dec_col is None:
                raise ValueError("area_deg2 not given and no RAmax/Decmax "
                                 "columns to fall back on; set "
                                 "WAVES_N_AREA_DEG2 or pass area_deg2.")
            area_deg2 = bbox_area_deg2(photoz_df[ra_col], photoz_df[dec_col])
            print(f"  WARNING: photo-z area not set; using the RA/Dec "
                  f"bounding box, {area_deg2:.2f} deg^2. This OVERESTIMATES "
                  f"the effective area (masking, non-rectangular footprint) "
                  f"so all deg^-2 counts are LOW. Set WAVES_N_AREA_DEG2.")

        bins = np.arange(0.0, z_max + dz / 2, dz)
        centres = 0.5 * (bins[:-1] + bins[1:])

        mags = photoz_df[mag_col].to_numpy()
        zs = photoz_df[z_col].to_numpy()
        errs = (photoz_df[zerr_col].to_numpy() if zerr_col in photoz_df.columns
                else None)
        wts = (photoz_df[weight_col].to_numpy() if weight_col is not None
               else None)
        if stack_pdfs and errs is None:
            raise ValueError(f"stack_pdfs=True needs the '{zerr_col}' column.")

        finite = np.isfinite(zs) & np.isfinite(mags) & (zs >= 0)

        for mlo, mhi in zip(obj.mag_edges[:-1], obj.mag_edges[1:]):
            label = cls.slice_label(mlo, mhi)

            if mlo >= maglim:
                if verbose:
                    print(f"  Skipping {label}: entirely fainter than the "
                          f"photo-z sample's flux limit "
                          f"Z < {fmt_mag(maglim)}.")
                continue
            incomplete = mhi > maglim
            if incomplete and not allow_incomplete:
                if verbose:
                    print(f"  Skipping {label}: straddles the flux limit "
                          f"Z < {fmt_mag(maglim)} (only the bright part of "
                          f"the slice is in the sample). Pass "
                          f"allow_incomplete=True to fit it anyway.")
                continue

            in_slice = finite & (mags >= mlo) & (mags < mhi)
            z_all = zs[in_slice]
            n_all = z_all.size
            in_range = z_all < z_max
            n_in = int(in_range.sum())
            if n_in < min_count:
                if verbose:
                    print(f"  Skipping {label}: only {n_in} galaxies with "
                          f"z < {fmt_mag(z_max)} (< min_count={min_count}).")
                continue

            tail_frac = 1.0 - n_in / max(n_all, 1)
            truncated = tail_frac > tail_tol
            w_all = wts[in_slice] if wts is not None else np.ones(n_all)

            if stack_pdfs:
                e_all = np.where(np.isfinite(errs[in_slice]),
                                 errs[in_slice], zerr_floor)
                e_all = np.maximum(e_all, zerr_floor)
                # every galaxy in the slice contributes, including those
                # whose POINT estimate is beyond z_max but whose PDF
                # leaks back inside it
                W, W2 = stack_gaussian_pdfs(z_all, e_all, bins, weights=w_all)
                norm = W.sum() * dz
                if norm <= 0:
                    continue
                density = W / norm
                pois = np.sqrt(W2) / norm
                z_med = weighted_median(centres, W)
            else:
                z_sel = z_all[in_range]
                w_sel = w_all[in_range]
                counts, _ = np.histogram(z_sel, bins=bins, weights=w_sel)
                sq, _ = np.histogram(z_sel, bins=bins, weights=w_sel ** 2)
                norm = counts.sum() * dz
                if norm <= 0:
                    continue
                density = counts / norm
                # sqrt(sum w^2) reduces to sqrt(N) for unit weights
                pois = np.sqrt(np.maximum(sq, w_sel.min() ** 2 if w_sel.size else 1.0)) / norm
                z_med = float(np.median(z_sel))

            sigma = obj._density_sigma(pois, density, lss_frac, sigma_floor_frac)

            if incomplete and verbose:
                print(f"  WARNING: fitting INCOMPLETE slice {label} "
                      f"(sample only contains Z < {fmt_mag(maglim)}).")

            obj._ingest(mlo, mhi, centres.copy(), density, sigma,
                        truncated=truncated,
                        # FULL slice count per deg^2 (not just z < z_max),
                        # so the untruncated fitted template -- which is
                        # normalised over [0, inf) -- carries the right
                        # absolute normalisation in the deg^-2 plots.
                        total=n_all / area_deg2,
                        z_median=z_med,
                        incomplete=incomplete)
            if verbose:
                est = "stacked Gaussian PDFs" if stack_pdfs else "point estimates"
                trunc_msg = (f"{100 * tail_frac:.2f}% beyond z = {fmt_mag(z_max)} "
                             f"-> fitted with the truncated-renormalised template"
                             if truncated else
                             f"{100 * tail_frac:.3f}% beyond z = {fmt_mag(z_max)} "
                             f"-> treated as untruncated")
                print(f"  Built photo-z n(z) for {label}: {n_all} galaxies "
                      f"({est}), {len(centres)} bins; {trunc_msg}.")

        if not obj.valid_slices:
            raise ValueError("No usable magnitude slices in the photo-z "
                             "sample with these edges/limits.")
        return obj

    # -----------------------------------------------------------
    @staticmethod
    def analytic_A(alpha, zc, beta):
        """
        A that makes A*z^alpha*exp[-(z/zc)^beta] integrate to 1 over
        z in [0, inf):

            integral = (zc^(alpha+1) / beta) * Gamma((alpha+1)/beta)
            A = 1 / integral
        """
        integral = (zc ** (alpha + 1) / beta) * gamma((alpha + 1.0) / beta)
        return 1.0 / integral

    @classmethod
    def model_func(cls, z, alpha, zc, beta):
        """Unit-area-normalized A*z^alpha*exp[-(z/zc)^beta], with A solved analytically."""
        A = cls.analytic_A(alpha, zc, beta)
        return A * z**alpha * np.exp(-(z / zc) ** beta)

    @staticmethod
    def truncated_model_func(z, alpha, zc, beta):
        """
        z^alpha * exp[-(z/zc)^beta] renormalised to unit area over the
        z array it is CALLED WITH (trapezoidal), rather than over
        [0, inf). Matches a density histogram that was unit-normalised
        over a truncated range (e.g. the mock's z < 0.8), so the shape
        parameters are fitted without truncation bias.

        NOTE: only meaningful when z is the full, ordered fitting grid
        -- which is exactly how curve_fit calls it. Do not evaluate it
        pointwise; for the fitted curve at arbitrary z use model_func
        (the untruncated unit-area form) instead.
        """
        f = z ** alpha * np.exp(-(z / zc) ** beta)
        return f / np.trapezoid(f, z)

    # -----------------------------------------------------------
    def _fit_slice(self, z_grid, density, sigma, func, p0, bounds,
                   fix=None):
        """
        Fit one slice from multiple starting points; the engine behind
        fit() and fit_profile_alpha(). `fix` is a dict holding any
        subset of {'alpha', 'zc', 'beta'} at fixed values; the rest are
        fitted. Returns None on total failure, else a dict with popt
        (always length-3: alpha, zc, beta), perr (0 for fixed params),
        pcov (of the FREE parameters only), chi2, n_free, at_bound.
        """
        fix = dict(fix or {})
        names = ['alpha', 'zc', 'beta']
        free_idx = [i for i, n in enumerate(names) if n not in fix]
        if not free_idx:
            raise ValueError("At least one of alpha/zc/beta must be free.")
        lo_b = np.asarray(bounds[0], float)
        hi_b = np.asarray(bounds[1], float)
        free_lo = lo_b[free_idx]
        free_hi = hi_b[free_idx]

        def assemble(free):
            it = iter(free)
            return [fix[n] if n in fix else next(it) for n in names]

        def fit_func(z, *free):
            return func(z, *assemble(free))

        kw = {}
        if sigma is not None:
            kw = {'sigma': sigma, 'absolute_sigma': True}

        best = None
        z_pk = max(float(z_grid[np.argmax(density)]), float(z_grid[1]))
        for cand in self._p0_candidates(z_grid, density, p0):
            a0, zc0, b0 = cand
            a0 = fix.get('alpha', a0)
            zc0 = fix.get('zc', zc0)
            b0 = fix.get('beta', b0)
            # re-seed the free scale/shape from the observed peak via the
            # mode relation z_pk = zc * (alpha/beta)^(1/beta):
            if 'zc' not in fix and 'alpha' in fix:
                zc0 = z_pk * (b0 / a0) ** (1.0 / b0)
            if 'alpha' not in fix and 'zc' in fix and z_pk > 0 and zc0 > 0:
                a0 = b0 * (z_pk / zc0) ** b0
            full0 = np.clip([a0, zc0, b0], lo_b, hi_b)
            p0_free = full0[free_idx]
            try:
                popt, pcov = curve_fit(
                    fit_func, z_grid, density,
                    p0=p0_free, bounds=(free_lo, free_hi),
                    maxfev=20000, **kw,
                )
            except Exception:
                continue
            resid = density - fit_func(z_grid, *popt)
            if sigma is not None:
                resid = resid / sigma
            chi2 = float(np.sum(resid ** 2))
            if best is None or chi2 < best[2]:
                best = (popt, pcov, chi2)

        if best is None:
            return None
        popt, pcov, chi2 = best
        at_bound = np.isclose(popt, free_lo, rtol=0, atol=1e-6) | \
            np.isclose(popt, free_hi, rtol=0, atol=1e-6)
        perr_free = np.sqrt(np.diag(pcov))

        full_popt = np.asarray(assemble(popt), float)
        full_perr = np.zeros(3)
        full_perr[free_idx] = perr_free
        bound_names = np.asarray(names)[free_idx][at_bound]

        return {
            'popt': full_popt, 'perr': full_perr, 'pcov': pcov,
            'chi2': chi2, 'n_free': len(free_idx),
            'fixed': {n: float(v) for n, v in fix.items()},
            'at_bound': bool(np.any(at_bound)),
            'bound_names': list(bound_names),
        }

    def _make_entry(self, mlo, mhi, z_grid, trunc, fit, incomplete=None):
        """Assemble a results-dict entry from a _fit_slice output."""
        alpha, zc, beta = fit['popt']
        entry = {
            "mlo": mlo, "mhi": mhi,
            "label": self.slice_label(mlo, mhi),
            "mag_centre": 0.5 * (mlo + mhi),
            "mag_width": mhi - mlo,
            "A": self.analytic_A(alpha, zc, beta),
            "alpha": alpha, "zc": zc, "beta": beta,
            "alpha_err": fit['perr'][0], "zc_err": fit['perr'][1],
            "beta_err": fit['perr'][2],
            "alpha_fixed": 'alpha' in fit.get('fixed', {}),
            "fixed": fit.get('fixed', {}),
            "z_max_used": z_grid[-1],
            "truncated": bool(trunc),
            "source": self.source,
            "chi2": fit['chi2'], "ndof": len(z_grid) - fit['n_free'],
            "at_bound": fit['at_bound'],
            "popt": fit['popt'], "pcov": fit['pcov'],
        }
        if incomplete is not None:
            entry["incomplete"] = bool(incomplete)
        return entry

    def _incomplete_flag(self, i):
        """Per-slice incomplete flag, or None for sources that don't set one."""
        if i < len(self.incomplete_slices):
            return self.incomplete_slices[i]
        return None

    # -----------------------------------------------------------
    @staticmethod
    def _p0_candidates(z_grid, density, user_p0):
        """
        Build a list of starting points for the (alpha, zc, beta) fit.

        The template has a well-known soft degeneracy (large alpha +
        tiny zc + beta < 1 can mimic a peaked shape over a finite
        range), so a single fixed p0 far from the solution can converge
        into that valley. Starts are therefore seeded from the DATA:
        for each trial (alpha0, beta0), zc0 is solved from the observed
        peak position via the mode relation

            z_peak = zc * (alpha / beta)^(1/beta)
            =>  zc0 = z_peak * (beta0 / alpha0)^(1/beta0),

        over a small grid of alpha0/beta0, plus the user-supplied p0.
        """
        z_peak = float(z_grid[np.argmax(density)])
        z_peak = max(z_peak, float(z_grid[1]))   # guard argmax at z~0
        cands = [tuple(user_p0)]
        for a0 in (1.0, 1.3, 2.0):
            for b0 in (1.5, 2.5, 3.5):
                zc0 = z_peak * (b0 / a0) ** (1.0 / b0)
                cands.append((a0, zc0, b0))
        return cands

    def fit(
        self,
        p0=(2.0, 0.15, 1.5),
        bounds=((0.1, 1e-4, 0.2), (8.0, 5.0, 8.0)),
        fix_alpha=None,
        fix_beta=None,
        fix_zc=None,
        zc_median_factor=1.0,
        verbose=True,
    ):
        """
        Fit each slice independently for (alpha, zc, beta), or -- with
        fix_alpha -- for (zc, beta) at fixed alpha. A is not free; it's
        set analytically so the curve integrates to 1 over [0, inf).

        If the free fit runs alpha to its bound and reports it
        unconstrained, that is the template's near-flat ridge (large
        alpha + small zc + small beta reproduce similar shapes over a
        finite z range). Two remedies, in order of preference:

        * fit_profile_alpha() -- profiles chi^2 over a grid of FIXED
          alpha values (each a well-conditioned 2-parameter fit) and
          picks the smallest alpha statistically consistent with the
          best, i.e. the tamest member of the family the data allow.
          Robust regardless of whether the data prefer small or large
          alpha. Use this when free alpha misbehaves.
        * fix_zc='median' -- pin the SCALE parameter to each slice's
          own median redshift (times zc_median_factor) and fit only
          (alpha, beta). Closest in spirit to Baugh & Efstathiou, who
          fixed the shape and tied zc to z_med. Because the ridge is a
          family of near-identical shapes, pinning zc to a data-derived
          scale simply SELECTS one representative on it: zc can no
          longer collapse toward 0, and the remaining parameters
          control nearly orthogonal features (alpha the low-z rise,
          beta the high-z cutoff). The medians come from from_mock
          (median of the truncated z < z_mock_max sample -- a slight
          underestimate of the true median for the faint slices, which
          is harmless here since zc is a representative choice, not a
          measurement), from_photoz (median of the photo-z point
          estimates, or the weighted median of the stack) or
          from_model (median of the predicted curve).
          fix_zc also accepts a plain float. zc_median_factor rescales
          the anchor, e.g. 1/1.412 = 0.708 reproduces the classic BE
          z_med-to-zc relation for their alpha=2, beta=3/2 shape.

          PER-SLICE OVERRIDES: each fix_* argument also accepts a dict
          keyed by slice label ('16-17.5', '19.5-20.5', ...) with an
          optional 'default' entry; a value of None frees the parameter
          for that slice. The main use: relax the median anchor for the
          FAINT slices, whose truncated (z < z_mock_max) median
          under-sits the true median while their free fits are well
          behaved anyway (broad distributions constrain the parameters;
          the ridge bites hardest in the narrow bright slices):

              fit(fix_zc={'default': 'median',
                          '19.5-20.5': None, '20.5-21.25': None})
        * fix_alpha / fix_beta -- hold shape parameters by hand.
          fix_alpha=2.0, fix_beta=1.5 together give the ORIGINAL
          one-parameter BE form (only zc fitted). Check the fixed-form
          chi^2 against the free fit's: if it is MUCH worse, the data
          genuinely prefer a different shape.

        Each slice is fitted from multiple starting points (the given
        p0 plus data-seeded starts, see _p0_candidates); the lowest
        chi^2 wins, and a warning is printed if the winner sits at a
        parameter bound.

        Source-dependent behaviour:
        - model slices (truncated=False): UNWEIGHTED least squares in
          linear density space against model_func, exactly as before.
        - mock and photo-z slices: weighted (sigma from from_mock /
          from_photoz: Poisson + LSS + floor) least squares, against
          truncated_model_func where the grid truncates the
          distribution (always for the mock, only for photo-z slices
          with real mass beyond z_max) and against model_func
          otherwise; the reported parameters always describe the full
          curve.

        Known caveats of the model route (deliberate, documented):
        unweighted linear-space L2 lets the peak dominate the loss and
        makes pcov indicative only; analytic_A normalises over [0, inf)
        vs the finite grid (<~1% effect with tail_tol=1e-2). The mock
        and photo-z routes avoid both via explicit sigma and the
        truncated fit.
        """
        self.results = []

        def _resolve(spec, label):
            # each fix_* may be a scalar/'median' applied to all slices,
            # or a dict keyed by slice label ('19.5-20.5', ...) with an
            # optional 'default' entry; a value of None means FREE for
            # that slice.
            if isinstance(spec, dict):
                return spec.get(label, spec.get('default'))
            return spec

        for i, ((mlo, mhi), density, z_grid) in enumerate(
                zip(self.valid_slices, self.hist_list, self.z_grids)):
            trunc = self.truncated[i] if self.truncated else False
            sigma = self.hist_sigma[i] if self.hist_sigma else None
            func = self.truncated_model_func if trunc else self.model_func
            label = self.slice_label(mlo, mhi)

            fa = _resolve(fix_alpha, label)
            fb = _resolve(fix_beta, label)
            fz = _resolve(fix_zc, label)

            fix = {}
            if fa is not None:
                fix['alpha'] = float(fa)
            if fb is not None:
                fix['beta'] = float(fb)
            if fz is not None:
                if isinstance(fz, str):
                    if fz != 'median':
                        raise ValueError("fix_zc must be a float, "
                                         "'median', None, or a per-slice "
                                         "dict of those.")
                    if not self.z_medians:
                        raise RuntimeError("No stored medians; rebuild via "
                                           "from_mock/from_photoz/from_model.")
                    fix['zc'] = zc_median_factor * self.z_medians[i]
                else:
                    fix['zc'] = float(fz)
                if verbose:
                    print(f"  {label}: zc fixed at {fix['zc']:.4f}"
                          + (f" (= {zc_median_factor:g} x median z "
                             f"{self.z_medians[i]:.4f})"
                             if isinstance(fz, str) else ""))
            elif fix_zc is not None and verbose:
                print(f"  {label}: zc left FREE (per-slice override).")

            fit = self._fit_slice(z_grid, density, sigma, func, p0, bounds,
                                  fix=fix)
            if fit is None:
                print(f"  Fit FAILED for {self.slice_label(mlo, mhi)} from "
                      f"every starting point; slice skipped.")
                continue
            if verbose and fit['at_bound']:
                print(f"  WARNING: {self.slice_label(mlo, mhi)} best fit "
                      f"sits at the bound for "
                      f"{', '.join(fit['bound_names'])} "
                      f"(popt = {np.round(fit['popt'], 4)}). Consider "
                      f"fit_profile_alpha() -- see the fit() docstring.")

            self.results.append(self._make_entry(
                mlo, mhi, z_grid, trunc, fit,
                incomplete=self._incomplete_flag(i)))
        return self.results

    # -----------------------------------------------------------
    def fit_profile_alpha(
        self,
        alpha_grid=None,
        dchi2=1.0,
        p0=(2.0, 0.15, 1.5),
        bounds=((0.1, 1e-4, 0.2), (8.0, 5.0, 8.0)),
        verbose=True,
    ):
        """
        Per-slice PROFILED fit over alpha: for each value on alpha_grid,
        alpha is held fixed and only (zc, beta) are fitted (each a
        well-conditioned 2-parameter problem, immune to the ridge
        runaway that plagues the free 3-parameter fit); chi^2(alpha) is
        recorded, and the adopted alpha is the SMALLEST value on the
        grid with

            chi^2(alpha) <= min(chi^2) + dchi2.

        Rationale for "smallest within dchi2" rather than the argmin:
        when the profile is flat (the unconstrained case), any alpha in
        the interval fits the DATA equally well, but they differ in the
        extrapolated tail -- larger alpha rides the degenerate valley
        into stretched-exponential tails. Choosing the smallest
        statistically-acceptable alpha resolves the tie toward the
        tamest, most conventional member of the family. When the
        profile has a genuine minimum, the rule returns (up to dchi2)
        that minimum. If the acceptable interval touches the TOP of the
        grid, alpha is genuinely unbounded above by these data; the
        adopted small-alpha fit is then a choice, not a measurement, and
        a note is printed.

        Each result entry additionally carries:
            'alpha_profile'  : (alpha_grid, chi2_array)
            'alpha_interval' : (lo, hi) alphas within dchi2 of the min

        Other parameters as in fit(). Populates self.results the same
        way, so summary(), plot(), be_params_dict() all work unchanged.
        """
        if alpha_grid is None:
            alpha_grid = np.geomspace(0.5, 8.0, 24)
        alpha_grid = np.asarray(alpha_grid, float)

        self.results = []

        for i, ((mlo, mhi), density, z_grid) in enumerate(
                zip(self.valid_slices, self.hist_list, self.z_grids)):
            trunc = self.truncated[i] if self.truncated else False
            sigma = self.hist_sigma[i] if self.hist_sigma else None
            func = self.truncated_model_func if trunc else self.model_func

            chi2s = np.full(alpha_grid.size, np.inf)
            fits = [None] * alpha_grid.size
            for j, a in enumerate(alpha_grid):
                f = self._fit_slice(z_grid, density, sigma, func, p0,
                                    bounds, fix={'alpha': a})
                if f is not None:
                    chi2s[j] = f['chi2']
                    fits[j] = f
            if not np.any(np.isfinite(chi2s)):
                print(f"  Profile FAILED for {self.slice_label(mlo, mhi)}; "
                      f"slice skipped.")
                continue

            chi2_min = np.nanmin(chi2s[np.isfinite(chi2s)])
            ok = chi2s <= chi2_min + dchi2
            j_pick = int(np.argmax(ok))          # smallest acceptable alpha
            a_lo = alpha_grid[ok][0]
            a_hi = alpha_grid[ok][-1]
            fit = fits[j_pick]

            unbounded_hi = bool(ok[-1])
            if verbose:
                msg = (f"  {self.slice_label(mlo, mhi)}: alpha profile min "
                       f"chi2/ndof = "
                       f"{chi2_min / (len(z_grid) - 2):.2f}; acceptable "
                       f"alpha in [{a_lo:.2f}, {a_hi:.2f}], adopting "
                       f"{alpha_grid[j_pick]:.2f}.")
                if unbounded_hi:
                    msg += (" NOTE: interval touches the top of the grid --"
                            " alpha is unbounded above by these data; the"
                            " adopted value is a (tamest-tail) choice.")
                print(msg)

            entry = self._make_entry(
                mlo, mhi, z_grid, trunc, fit,
                incomplete=self._incomplete_flag(i))
            entry['alpha_profile'] = (alpha_grid.copy(), chi2s.copy())
            entry['alpha_interval'] = (float(a_lo), float(a_hi))
            entry['alpha_unbounded_above'] = unbounded_hi
            self.results.append(entry)
        return self.results

    # -----------------------------------------------------------
    def be_params_dict(self, norm=1.0, label_fmt="{lo}<Z<{hi}"):
        """
        Export the fitted parameters in EXACTLY the form and ORDER that
        angular_clustering_plots.BE_PARAMS_BY_MAG_BIN expects:

            {'16<Z<17.5': (zc, alpha, beta, norm), ...}

        Note the order: (zc, alpha, beta, norm) -- NOT the (alpha, zc,
        beta) order of summary()/popt. Copying by hand between the two
        conventions is exactly where a silent zc/alpha swap can creep
        in; use this and paste the printed dict verbatim.
        """
        if not self.results:
            raise RuntimeError("Call .fit() first.")
        out = {}
        for r in self.results:
            label = label_fmt.format(lo=fmt_mag(r["mlo"]), hi=fmt_mag(r["mhi"]))
            out[label] = (round(float(r["zc"]), 4), round(float(r["alpha"]), 4),
                          round(float(r["beta"]), 4), norm)
        print("BE_PARAMS_BY_MAG_BIN = {")
        for k, v in out.items():
            print(f"    '{k}': {v},")
        print("}")
        return out

    # -----------------------------------------------------------
    def summary(self):
        if not self.results:
            raise RuntimeError("Call .fit() first.")
        print(f"source = {self.source}")
        print(f"{'slice':>14} {'m_cen':>7} {'A':>12} {'alpha':>10} {'z_c':>10} "
              f"{'beta':>10} {'peak z':>10} {'z_max used':>12} {'trunc':>6}")
        for r in self.results:
            # mode of A*z^alpha*exp[-(z/zc)^beta] (dlnf/dz=0): z_peak = zc*(alpha/beta)^(1/beta)
            z_peak = r["zc"] * (r["alpha"] / r["beta"]) ** (1.0 / r["beta"]) if r["alpha"] > 0 else 0.0
            trunc = 'yes' if r.get("truncated") else 'no'
            print(f"{r['label']:>14} {r['mag_centre']:7.3f} {r['A']:12.4f} {r['alpha']:10.4f} "
                  f"{r['zc']:10.4f} {r['beta']:10.4f} {z_peak:10.4f} {r['z_max_used']:12.2f} "
                  f"{trunc:>6}")

    # -----------------------------------------------------------
    def plot(self, filename="general_nz_fit.png", dpi=150):
        n_slices = len(self.results)
        fig, axes = plt.subplots(1, n_slices, figsize=(3 * n_slices, 3), sharey=True)

        data_label = {'mock': "mock n(z)",
                      'photoz': "photo-z n(z)"}.get(self.source, "model shape")
        for idx, (r, density, z_grid) in enumerate(zip(self.results, self.hist_list, self.z_grids)):
            ax = axes[idx] if n_slices > 1 else axes
            sigma = self.hist_sigma[idx] if self.hist_sigma else None
            if sigma is not None:
                ax.errorbar(z_grid, density, yerr=sigma, fmt="o", ms=2,
                            lw=0.7, label=data_label)
            else:
                ax.plot(z_grid, density, "o", ms=2, label=data_label)
            if r.get("truncated"):
                # compare like with like: the truncated-renormalised
                # template, which is what was actually fitted
                fitted = self.truncated_model_func(z_grid, r["alpha"], r["zc"], r["beta"])
                ax.axvline(z_grid[-1], ls=":", lw=0.8, color="grey")
            else:
                fitted = self.model_func(z_grid, r["alpha"], r["zc"], r["beta"])
            ax.plot(z_grid, fitted, "-", label="fitted template")
            ax.set_title(r["label"])
            ax.set_xlabel("z")

        (axes[0] if n_slices > 1 else axes).set_ylabel("dN/dz (normalized)")
        (axes[0] if n_slices > 1 else axes).legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(plot_path(filename), dpi=dpi)
        print(f"\nSaved plot to {filename}")

    # -----------------------------------------------------------
    def plot_vs_mock(
        self,
        model,
        mock_df=None,
        mock_area_deg2=None,
        z_mock_max=0.8,
        mock_maglim=21.25,
        dz=0.02,
        z_col="redshift_observed",
        mag_col="mag_Z_VISTA",
        photoz_df=None,
        photoz_area_deg2=None,
        photoz_z_col="photoZ",
        photoz_mag_col="mag_Zt",
        photoz_maglim=21.25,
        photoz_z_max=None,
        filename="nz_vs_sharks.png",
        dpi=150,
    ):
        """
        Overplot the SHARKS mock n(z|m) histograms AND (optionally) the
        WAVES-N photo-z n(z|m) on the LF-model predictions and fitted
        templates, per magnitude slice, in ABSOLUTE units of
        counts / dz / deg^2 (so no normalization ambiguity from the
        mock's z < z_mock_max truncation).

        The SHARKS deep mock is only complete to z = 0.8 and Z < 21.25
        over the WAVES-Deep-sized WD footprint (~50.6 deg^2):
        - the mock histogram is only drawn up to z_mock_max, with a
          dotted vertical line marking the truncation; the model curve
          continues beyond it,
        - slices that straddle the Z < 21.25 flux limit are flagged as
          INCOMPLETE (only the m < 21.25 part of the slice is present
          in the mock, so the mock histogram is a lower bound there),
        - slices entirely fainter than 21.25 get no mock overlay.

        The photo-z sample has no z limit, so its histogram runs to
        photoz_z_max (default: the widest fitting grid). Any offset in
        overall AMPLITUDE between it and the mock is an area/selection
        issue (see compare_slice_stats) rather than an n(z) shape one.
        """
        if not self.results:
            raise RuntimeError("Call .fit() first.")
        if mock_df is not None and mock_area_deg2 is None:
            mock_area_deg2 = survey_area_deg2(*WD)
        if photoz_df is not None and photoz_area_deg2 is None:
            photoz_area_deg2 = WAVES_N_AREA_DEG2
            if photoz_area_deg2 is None:
                photoz_area_deg2 = bbox_area_deg2(photoz_df["RAmax"],
                                                  photoz_df["Decmax"])
                print(f"  WARNING: photo-z area not set; bounding box "
                      f"{photoz_area_deg2:.2f} deg^2 used (overestimate).")
        if photoz_z_max is None:
            photoz_z_max = max(max(zg[-1] for zg in self.z_grids), z_mock_max)

        bins = np.arange(0.0, z_mock_max + dz, dz)
        centres = 0.5 * (bins[:-1] + bins[1:])
        pz_bins = np.arange(0.0, photoz_z_max + dz, dz)
        pz_centres = 0.5 * (pz_bins[:-1] + pz_bins[1:])

        n_slices = len(self.results)
        fig, axes = plt.subplots(1, n_slices, figsize=(3 * n_slices, 3.2))
        if n_slices == 1:
            axes = [axes]

        for idx, (r, z_grid) in enumerate(zip(self.results, self.z_grids)):
            ax = axes[idx]
            mlo, mhi = r["mlo"], r["mhi"]
            notes = []

            # model prediction and fitted template, per deg^2
            model_abs = model.predict_dNdz_slice(z_grid, mlo, mhi, area_deg2=1.0)
            total = self.slice_totals[idx]
            fitted_abs = total * self.model_func(z_grid, r["alpha"], r["zc"], r["beta"])
            ax.plot(z_grid, model_abs, "-", lw=1.2, label="LF model")
            ax.plot(z_grid, fitted_abs, "--", lw=1.2, label="fitted template")

            # mock overlay
            if mock_df is not None:
                if mlo < mock_maglim:
                    y, yerr = hist_per_deg2(mock_df, mlo, mhi, bins, z_col,
                                            mag_col, mock_area_deg2)
                    ax.errorbar(centres, y, yerr=yerr, fmt=".", ms=3, lw=0.8,
                                label="SHARKS deep", zorder=5)
                    if mhi > mock_maglim:
                        notes.append(f"mock Z<{fmt_mag(mock_maglim)}")
                else:
                    notes.append(f"no mock: Z<{fmt_mag(mock_maglim)}")

            # photo-z overlay
            if photoz_df is not None and mlo < photoz_maglim:
                y, yerr = hist_per_deg2(photoz_df, mlo, mhi, pz_bins,
                                        photoz_z_col, photoz_mag_col,
                                        photoz_area_deg2)
                ax.errorbar(pz_centres, y, yerr=yerr, fmt="s", ms=2, lw=0.6,
                            alpha=0.8, label="WAVES-N photo-z", zorder=4)
                if mhi > photoz_maglim:
                    notes.append(f"photo-z Z<{fmt_mag(photoz_maglim)}")

            title = r["label"] + (f"  ({'; '.join(notes)})" if notes else "")
            ax.set_title(title, fontsize=9 if notes else 10)
            ax.axvline(z_mock_max, ls=":", lw=0.8, color="grey")
            ax.set_xlabel("z")
            ax.set_xlim(0, max(z_grid[-1], z_mock_max))

        axes[0].set_ylabel(r"dN/dz  [deg$^{-2}$]")
        axes[0].legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(plot_path(filename), dpi=dpi)
        print(f"\nSaved model-vs-data comparison to {filename}")

    # -----------------------------------------------------------
    def plot_paper(
        self,
        model,
        mock_df=None,
        mock_area_deg2=None,
        z_mock_max=0.8,
        mock_maglim=21.25,
        dz=0.02,
        z_col="redshift_observed",
        mag_col="mag_Z_VISTA",
        photoz_df=None,
        photoz_area_deg2=None,
        photoz_z_col="photoZ",
        photoz_mag_col="mag_Zt",
        photoz_maglim=21.25,
        z_plot_max=None,
        yscale="log",
        cmap="rainbow",
        filename="nz_vs_sharks_paper",
        dpi=300,
    ):
        """
        Publication-quality single-panel version of the comparison:
        every magnitude slice overlaid on ONE set of axes, one colour
        per slice, with

            solid line       = LF forward-model dN/dz,
            dashed line      = fitted A z^alpha exp[-(z/zc)^beta] template,
            step histogram   = SHARKS deep mock,
            dash-dot step    = WAVES-N photo-z n(z),

        all in absolute counts / dz / deg^2. Colour encodes the slice;
        line style / histogram encodes the component -- so the figure
        carries two legends (slices by colour, components by style).

        SHARKS caveats are handled as in plot_vs_mock: the mock is only
        drawn to z_mock_max (dotted vertical line), slices straddling
        the Z < mock_maglim flux limit are marked incomplete in the
        legend, and slices entirely fainter than the limit get no
        histogram.

        Saves both <filename>.pdf (vector, for the paper) and
        <filename>.png.
        """
        from matplotlib.lines import Line2D

        if not self.results:
            raise RuntimeError("Call .fit() first.")
        if mock_df is not None and mock_area_deg2 is None:
            mock_area_deg2 = survey_area_deg2(*WD)
        if photoz_df is not None and photoz_area_deg2 is None:
            photoz_area_deg2 = WAVES_N_AREA_DEG2
            if photoz_area_deg2 is None:
                photoz_area_deg2 = bbox_area_deg2(photoz_df["RAmax"],
                                                  photoz_df["Decmax"])
                print(f"  WARNING: photo-z area not set; bounding box "
                      f"{photoz_area_deg2:.2f} deg^2 used (overestimate).")
        if z_plot_max is None:
            z_plot_max = max(max(zg[-1] for zg in self.z_grids), z_mock_max)

        bins = np.arange(0.0, z_mock_max + dz, dz)
        pz_bins = np.arange(0.0, z_plot_max + dz, dz)
        n_slices = len(self.results)
        colours = plt.get_cmap(cmap)(np.linspace(0.0, 0.9, n_slices))

        with plt.rc_context({
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "axes.linewidth": 0.8,
            "xtick.direction": "in", "ytick.direction": "in",
            "xtick.top": True, "ytick.right": True,
            "xtick.minor.visible": True, "ytick.minor.visible": True,
        }):
            fig, ax = plt.subplots(figsize=(7.0, 5.0))

            slice_handles = []
            for r, z_grid, total, col in zip(self.results, self.z_grids,
                                             self.slice_totals, colours):
                mlo, mhi = r["mlo"], r["mhi"]

                # LF forward model (solid) and fitted template (dashed)
                model_abs = model.predict_dNdz_slice(z_grid, mlo, mhi, area_deg2=1.0)
                fitted_abs = total * self.model_func(z_grid, r["alpha"], r["zc"], r["beta"])
                ax.plot(z_grid, model_abs, "-", color=col, lw=1.6, zorder=3)
                ax.plot(z_grid, fitted_abs, "--", color=col, lw=1.4, zorder=4)

                label = rf"${fmt_mag(mlo)} \leq Z < {fmt_mag(mhi)}$"

                # SHARKS mock as a step histogram in the same colour
                if mock_df is not None:
                    if mlo < mock_maglim:
                        y, _ = hist_per_deg2(mock_df, mlo, mhi, bins, z_col,
                                             mag_col, mock_area_deg2)
                        ax.stairs(y, bins, color=col, lw=1.1, alpha=0.85, zorder=2)
                        if mhi > mock_maglim:
                            label += rf" (mock $Z<{fmt_mag(mock_maglim)}$)"
                    else:
                        label += " (no mock)"

                # WAVES-N photo-z as a dash-dot step in the same colour
                if photoz_df is not None and mlo < photoz_maglim:
                    y, _ = hist_per_deg2(photoz_df, mlo, mhi, pz_bins,
                                         photoz_z_col, photoz_mag_col,
                                         photoz_area_deg2)
                    ax.stairs(y, pz_bins, color=col, lw=1.1, ls="-.",
                              alpha=0.9, zorder=2)

                slice_handles.append(Line2D([], [], color=col, lw=3, label=label))

            if mock_df is not None:
                ax.axvline(z_mock_max, ls=":", lw=0.9, color="0.4", zorder=1)
                ax.annotate("SHARKS limit", xy=(z_mock_max, 0.985),
                            xycoords=("data", "axes fraction"),
                            xytext=(4, 0), textcoords="offset points",
                            rotation=90, va="top", ha="left", fontsize=8, color="0.4")

            #ax.set_yscale(yscale)
            ax.set_xlim(0.0, z_plot_max)
            ax.set_xlabel(r"redshift $z$", fontsize=12)
            ax.set_ylabel(r"$\mathrm{d}N/\mathrm{d}z\;\;[\mathrm{deg}^{-2}]$", fontsize=12)

            # legend 1: colour -> magnitude slice
            leg1 = ax.legend(handles=slice_handles, loc="upper right", fontsize=8,
                             frameon=False, title="magnitude slice", title_fontsize=9)
            ax.add_artist(leg1)
            # legend 2: style -> component
            style_handles = [
                Line2D([], [], color="k", ls="-", lw=1.6, label="LF forward model"),
                Line2D([], [], color="k", ls="--", lw=1.4, label="fitted template"),
            ]
            if mock_df is not None:
                style_handles.append(
                    Line2D([], [], color="k", ls="-", lw=1.1, drawstyle="steps-mid",
                           alpha=0.85, label="SHARKS deep mock"))
            if photoz_df is not None:
                style_handles.append(
                    Line2D([], [], color="k", ls="-.", lw=1.1, drawstyle="steps-mid",
                           alpha=0.9, label="WAVES-N photo-z"))
            ax.legend(handles=style_handles, loc="lower right", fontsize=8, frameon=False)

            fig.tight_layout()
            fig.savefig(plot_path(f"{filename}.png"), dpi=dpi, bbox_inches="tight")
        print(f"\nSaved paper figure to {filename}.png")

    def plot_paper_shape(
        self,
        model,
        mock_df=None,
        z_mock_max=0.8,
        mock_maglim=21.25,
        dz=0.02,
        z_col="redshift_observed",
        mag_col="mag_Z_VISTA",
        photoz_df=None,
        photoz_z_col="photoZ",
        photoz_mag_col="mag_Zt",
        photoz_maglim=21.25,
        z_plot_max=None,
        norm_zmax=None,
        n_curve=300,
        show_errors=False,
        yscale="linear",
        cmap="rainbow",
        filename="nz_shape_paper",
        dpi=300,
    ):
        """
        SHAPE version of plot_paper: identical layout and encoding, but
        every component is renormalised to unit area over a COMMON
        redshift range [0, norm_zmax], so the y axis is
        n(z) = N^-1 dN/dz and no area, normalisation or completeness
        factor enters the comparison at all.

        Encoding, as in plot_paper:
            solid line     = LF forward-model dN/dz,
            dashed line    = fitted A z^alpha exp[-(z/zc)^beta],
            step histogram = SHARKS deep mock,
            dash-dot step  = WAVES-N photo-z n(z),
        colour = magnitude slice, style = component, two legends.

        norm_zmax : float or None
            Range over which EVERY curve and histogram is normalised.
            Defaults to z_mock_max when the mock is overlaid (the only
            range on which all four components exist), else z_plot_max.

            This is the one parameter that matters here. The mock has
            no galaxies beyond z_mock_max, so it can only ever be
            normalised over [0, z_mock_max]; the model, template and
            photo-z all have real mass beyond it. Normalising them over
            their full range while the mock is normalised over [0, 0.8]
            would push the mock ABOVE everything else by 1/(1 - tail
            fraction) -- a pure normalisation artefact that looks
            exactly like the mock over-predicting low-z galaxies. With
            a common norm_zmax the four are directly comparable inside
            the range; outside it the curves are still drawn (out to
            z_plot_max) but carry the normalisation set inside, so read
            the region beyond the dotted line as "tail relative to the
            z < 0.8 population", not as an independently normalised
            n(z).

            If you are NOT overlaying the mock, leave it at the default
            (z_plot_max) -- then every component is normalised over its
            full plotted extent and the curves are true unit-area n(z).

        show_errors : bool
            Draw Poisson error bars on the histogram points as well as
            the steps. Off by default: with ~10^5 photo-z galaxies per
            slice they are invisible, and the real uncertainty is the
            LSS + systematic budget encoded in from_photoz's lss_frac /
            sigma_floor_frac, not sqrt(N).

        Saves both <filename>.pdf and <filename>.png.
        """
        from matplotlib.lines import Line2D

        if not self.results:
            raise RuntimeError("Call .fit() first.")

        if z_plot_max is None:
            z_plot_max = max(max(zg[-1] for zg in self.z_grids),
                             z_mock_max if mock_df is not None else 0.0)
        if norm_zmax is None:
            norm_zmax = z_mock_max if mock_df is not None else z_plot_max
        norm_zmax = float(min(norm_zmax, z_plot_max))

        mock_norm_zmax = norm_zmax
        if mock_df is not None and norm_zmax > z_mock_max:
            mock_norm_zmax = z_mock_max
            print(f"  WARNING: norm_zmax = {norm_zmax:g} exceeds the mock's "
                  f"completeness limit z = {z_mock_max:g}, so the mock is "
                  f"normalised over [0, {z_mock_max:g}] while everything "
                  f"else is normalised over [0, {norm_zmax:g}]. The mock "
                  f"histogram will sit HIGH by the missing tail fraction; "
                  f"set norm_zmax <= {z_mock_max:g} for a fair comparison.")

        bins = np.arange(0.0, z_mock_max + dz, dz)
        pz_bins = np.arange(0.0, z_plot_max + dz, dz)
        pz_centres = 0.5 * (pz_bins[:-1] + pz_bins[1:])
        centres = 0.5 * (bins[:-1] + bins[1:])

        # one common curve grid for all slices, so the model and the
        # template are normalised over exactly the same support as the
        # histograms (self.z_grids have per-slice extents and would not be)
        z_curve = np.linspace(1e-4, z_plot_max, n_curve)

        n_slices = len(self.results)
        colours = plt.get_cmap(cmap)(np.linspace(0.0, 0.9, n_slices))

        with plt.rc_context({
            "font.family": "serif",
            "mathtext.fontset": "dejavuserif",
            "axes.linewidth": 0.8,
            "xtick.direction": "in", "ytick.direction": "in",
            "xtick.top": True, "ytick.right": True,
            "xtick.minor.visible": True, "ytick.minor.visible": True,
        }):
            fig, ax = plt.subplots(figsize=(7.0, 5.0))

            slice_handles = []
            for r, col in zip(self.results, colours):
                mlo, mhi = r["mlo"], r["mhi"]

                # LF forward model (solid), unit area over [0, norm_zmax]
                model_abs = model.predict_dNdz_slice(z_curve, mlo, mhi,
                                                     area_deg2=1.0)
                m_norm = integrate_range(model_abs, z_curve, norm_zmax)
                if m_norm > 0:
                    ax.plot(z_curve, model_abs / m_norm, "-", color=col,
                            lw=1.6, zorder=3)

                # fitted template (dashed). model_func is already unit
                # area over [0, inf); renormalising it over [0, norm_zmax]
                # is what puts it on the same footing as the histograms.
                fit_curve = self.model_func(z_curve, r["alpha"], r["zc"],
                                            r["beta"])
                f_norm = integrate_range(fit_curve, z_curve, norm_zmax)
                if f_norm > 0:
                    ax.plot(z_curve, fit_curve / f_norm, "--", color=col,
                            lw=1.4, zorder=4)

                label = rf"${fmt_mag(mlo)} \leq Z < {fmt_mag(mhi)}$"  # noqa: F821

                # SHARKS mock, unit area over [0, mock_norm_zmax]
                if mock_df is not None:
                    if mlo < mock_maglim:
                        y, yerr = hist_shape(mock_df, mlo, mhi, bins, z_col,
                                             mag_col, norm_zmax=mock_norm_zmax)
                        ax.stairs(y, bins, color=col, lw=1.1, alpha=0.85,
                                  zorder=2)
                        if show_errors:
                            ax.errorbar(centres, y, yerr=yerr, fmt="none",
                                        ecolor=col, elinewidth=0.6, alpha=0.6,
                                        zorder=2)
                        if mhi > mock_maglim:
                            label += rf" (mock $Z<{fmt_mag(mock_maglim)}$)"  # noqa: F821
                    else:
                        label += " (no mock)"

                # WAVES-N photo-z, unit area over [0, norm_zmax]
                if photoz_df is not None and mlo < photoz_maglim:
                    y, yerr = hist_shape(photoz_df, mlo, mhi, pz_bins,
                                         photoz_z_col, photoz_mag_col,
                                         norm_zmax=norm_zmax)
                    ax.stairs(y, pz_bins, color=col, lw=1.1, ls="-.",
                              alpha=0.9, zorder=2)
                    if show_errors:
                        ax.errorbar(pz_centres, y, yerr=yerr, fmt="none",
                                    ecolor=col, elinewidth=0.6, alpha=0.6,
                                    zorder=2)

                slice_handles.append(Line2D([], [], color=col, lw=3,
                                            label=label))

            if mock_df is not None:
                ax.axvline(z_mock_max, ls=":", lw=0.9, color="0.4", zorder=1)
                ax.annotate("SHARKS limit", xy=(z_mock_max, 0.985),
                            xycoords=("data", "axes fraction"),
                            xytext=(4, 0), textcoords="offset points",
                            rotation=90, va="top", ha="left",
                            fontsize=8, color="0.4")
            if norm_zmax < z_plot_max:
                ax.axvspan(norm_zmax, z_plot_max, color="0.9", alpha=0.35,
                           zorder=0, lw=0)

            ax.set_yscale(yscale)
            ax.set_xlim(0.0, z_plot_max)
            ax.set_ylim(bottom=0.0 if yscale == "linear" else None)
            ax.set_xlabel(r"redshift $z$", fontsize=12)
            ax.set_ylabel(r"$n(z) = N^{-1}\,\mathrm{d}N/\mathrm{d}z$",
                          fontsize=12)
            ax.annotate(rf"unit area over $0 < z < {norm_zmax:g}$",
                        xy=(0.02, 0.02), xycoords="axes fraction",
                        fontsize=8, color="0.35")

            leg1 = ax.legend(handles=slice_handles, loc="upper right",
                             fontsize=8, frameon=False,
                             title="magnitude slice", title_fontsize=9)
            ax.add_artist(leg1)
            style_handles = [
                Line2D([], [], color="k", ls="-", lw=1.6,
                       label="LF forward model"),
                Line2D([], [], color="k", ls="--", lw=1.4,
                       label="fitted template"),
            ]
            if mock_df is not None:
                style_handles.append(
                    Line2D([], [], color="k", ls="-", lw=1.1,
                           drawstyle="steps-mid", alpha=0.85,
                           label="SHARKS deep mock"))
            if photoz_df is not None:
                style_handles.append(
                    Line2D([], [], color="k", ls="-.", lw=1.1,
                           drawstyle="steps-mid", alpha=0.9,
                           label="WAVES-N photo-z"))
            ax.legend(handles=style_handles, loc="lower right", fontsize=8,
                      frameon=False)

            fig.tight_layout()
            # NOTE the tuple: plot_paper currently has `for ext in ("png")`,
            # which iterates the CHARACTERS of the string and writes
            # <filename>.p, .n, .g instead of a pdf and a png.

            fig.savefig(plot_path(f"{filename}.png"), dpi=dpi, bbox_inches="tight")
        print(f"\nSaved paper shape figure to {filename}.pdf / .png")

"""
Shape-only (unit-area) counterpart of GeneralNzFitter.plot_paper.

Two module-level helpers (put them next to hist_per_deg2) and one method
(put it in GeneralNzFitter, next to plot_paper). No area enters anywhere:
survey_area_deg2(*WD) and WAVES_N_AREA_DEG2 are not used, and neither is
self.slice_totals -- which is the point, since every absolute-count
offset (masking, effective area, photometric-system offsets, residual
stellar contamination) drops out of a unit-area comparison and only the
n(z) SHAPE is left.
"""


# =====================================================================
# helpers (module level, alongside hist_per_deg2)
# =====================================================================
def integrate_range(y, x, zmax=None):
    """Trapezoidal integral of y(x) over x <= zmax (all x if zmax=None)."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    m = np.ones_like(x, dtype=bool) if zmax is None else (x <= zmax)
    if m.sum() < 2:
        return 0.0
    return float(np.trapezoid(y[m], x[m]))


def hist_shape(df, mlo, mhi, bins, z_col, mag_col, norm_zmax=None):
    """
    Unit-area n(z) histogram of one magnitude slice (+ its Poisson
    error), normalised over [0, norm_zmax] rather than over the whole
    binning. Normalising over an explicit range -- the SAME range used
    for every other component in the figure -- is what makes a
    z-truncated sample (the mock, complete only to z = 0.8) comparable
    with an untruncated one: normalise each over [0, 0.8] and the two
    shapes can be laid on top of each other; normalise each over its
    own full range and the truncated one sits systematically high by
    the missing tail fraction.
    """
    y, yerr = hist_per_deg2(df, mlo, mhi, bins, z_col, mag_col, 1.0)  # noqa: F821
    centres = 0.5 * (bins[:-1] + bins[1:])
    widths = np.diff(bins)
    m = np.ones_like(centres, dtype=bool) if norm_zmax is None else (centres <= norm_zmax)
    norm = float(np.sum(y[m] * widths[m]))
    if norm <= 0:
        return np.full_like(y, np.nan), np.full_like(yerr, np.nan)
    return y / norm, yerr / norm


# =====================================================================
# method (paste into GeneralNzFitter, next to plot_paper)
# =====================================================================


# =====================================================================
# usage, in the __main__ block next to the existing plot_paper call
# =====================================================================
#     gen_fitter.plot_paper_shape(
#         model,
#         mock_df=mock,
#         z_mock_max=0.8,
#         mock_maglim=21.25,
#         photoz_df=photoz,
#         norm_zmax=0.8,          # common range: everything on the same footing
#         z_plot_max=1.2,
#         filename=f"nz_shape_paper_{NZ_SOURCE}",
#     )
#
#     # mock left out -> true unit-area n(z) over the full plotted range
#     gen_fitter.plot_paper_shape(
#         model, photoz_df=photoz, z_plot_max=1.2,
#         filename=f"nz_shape_paper_photoz_only_{NZ_SOURCE}",
#     )
# =====================================================================
# 4. Example usage
# =====================================================================
if __name__ == "__main__":
    # --------------------------------------------------------------
    # THE SWITCH: 'model'  fits the templates to the LF forward model,
    #             'mock'   fits them to the SHARKS deep n(z|m),
    #             'photoz' fits them to the WAVES-N photo-z n(z|m).
    # --------------------------------------------------------------
    NZ_SOURCE = "model"        # 'model', 'mock' or 'photoz'

    SHARKS_PATH = "/Users/sp624AA/Downloads/groupfinding_comp_mocks/fibre_incomplete_mocks.parquet"
    PHOTOZ_PATH = "/Users/sp624AA/Downloads/qmost_spv/WAVES-N_Photoz_Combined_Sabine Bellstedt_v3.parquet"
    PHOTOM_PATH = "/Users/sp624AA/Downloads/waves_data/reduced_cats/WAVES_N_Z_2125_reduced.parquet"
    STARGAL_PATH = "/Users/sp624AA/Downloads/waves_data/WAVES-N_d1m3p1f1_Z22_stargal.parquet"

    # Effective unmasked area of the WAVES-N photo-z sample [deg^2].
    # SET THIS from your mask; it only rescales absolute counts.
    WAVES_N_AREA_DEG2 = 499.5

    mag_edges = np.array([16, 17.5, 18.5, 19.5, 20.5, 21.25, 22])
    model = SchechterNzModel(freeze_evolution=False)   # smooth freeze at zfit_max, polynomial VISTA-Z K(z)

    # sanity-check plot of the original cumulative flux-limited predictions
    z_grid = np.linspace(0.001, 0.5, 200)
    model.plot_flux_limited(
        z_grid,
        samples=[(21.1, 1200.0, "WAVES-Wide"), (21.25, 65.0, "WAVES-Deep")],
        filename="predicted_Nz.png",
    )

    mock = None
    try:
        mock = load_sharks_mock(SHARKS_PATH, region="deep")
    except (FileNotFoundError, OSError):
        print(f"\nSHARKS mock not found at '{SHARKS_PATH}'.")

    photoz = None
    try:
        photoz = load_waves_photoz(PHOTOZ_PATH, PHOTOM_PATH, STARGAL_PATH,
                                   mag_limits={"mag_Zt": 21.25})
    except (FileNotFoundError, OSError):
        print(f"\nWAVES-N photo-z catalogue not found at '{PHOTOZ_PATH}' / "
              f"'{PHOTOM_PATH}' / '{STARGAL_PATH}'.")

    # Like-for-like sanity check of counts and median z (z < 0.8 for both)
    if mock is not None and photoz is not None and WAVES_N_AREA_DEG2:
        compare_slice_stats(mag_edges, mock=mock, photoz=photoz,
                            photoz_area_deg2=WAVES_N_AREA_DEG2, z_max=0.8)

    if NZ_SOURCE == "mock":
        if mock is None:
            raise SystemExit("NZ_SOURCE='mock' but the SHARKS mock could "
                             "not be loaded.")
        # Direct empirical route: fit the templates to the mock's own
        # n(z|m), truncation at z=0.8 handled inside (see from_mock /
        # fit docstrings). The 21.25-22 slice has no mock galaxies and
        # is skipped -- alias it to 20.5-21.25 downstream in the
        # clustering module.
        gen_fitter = GeneralNzFitter.from_mock(
            mock,
            mag_edges=mag_edges,
            z_mock_max=0.8,
            mock_maglim=21.25,
        )
    elif NZ_SOURCE == "photoz":
        if photoz is None:
            raise SystemExit("NZ_SOURCE='photoz' but the WAVES-N photo-z "
                             "catalogue could not be loaded.")
        # Real-data route: n(z|m) of the photo-z POINT ESTIMATES, i.e.
        # the redshift distribution of the sample you actually
        # correlate (already smoothed by the photo-z errors -- see
        # from_photoz for what that does and does not mean).
        gen_fitter = GeneralNzFitter.from_photoz(
            photoz,
            mag_edges=mag_edges,
            z_max=1.2,
            maglim=21.25,
            area_deg2=WAVES_N_AREA_DEG2,
            stack_pdfs=False,      # True to test the error-broadened upper bound
        )
    else:
        gen_fitter = GeneralNzFitter.from_model(model, mag_edges=mag_edges)

    if NZ_SOURCE == "mock":
        # BE-style: pin zc to each slice's median z, fit (alpha, beta) --
        # EXCEPT the two faintest mock slices, which fit well fully free
        # and whose truncated (z < 0.8) median would bias the anchor.
        # Alternatives: gen_fitter.fit_profile_alpha(), or the original
        # one-parameter BE form gen_fitter.fit(fix_alpha=2.0, fix_beta=1.5).
        gen_fitter.fit(fix_zc={'default': 'median',
                               '19.5-20.5': None,
                               '20.5-21.25': None})
    elif NZ_SOURCE == "photoz":
        # The photo-z slices are not z-truncated, so their medians are
        # unbiased anchors for every slice. Start free; if alpha runs to
        # its bound (the template ridge), switch to fit_profile_alpha()
        # or to the median anchor below.
        gen_fitter.fit()
        # gen_fitter.fit(fix_zc='median')
        # gen_fitter.fit_profile_alpha()
    else:
        gen_fitter.fit()

    gen_fitter.summary()
    gen_fitter.plot(filename=f"general_nz_fit_{NZ_SOURCE}.png")

    # Ready-to-paste dict for angular_clustering_plots.BE_PARAMS_BY_MAG_BIN,
    # in the correct (zc, alpha, beta, norm) order.
    gen_fitter.be_params_dict()

    # ------------------------------------------------------------
    # Comparison plots: LF model vs SHARKS vs photo-z (any subset)
    # ------------------------------------------------------------
    if mock is not None or photoz is not None:
        gen_fitter.plot_vs_mock(
            model,
            mock_df=mock,
            mock_area_deg2=survey_area_deg2(*WD),   # ~50.6 deg^2, exact spherical area
            z_mock_max=0.8,
            mock_maglim=21.25,
            photoz_df=photoz,
            photoz_area_deg2=WAVES_N_AREA_DEG2,
            filename=f"nz_vs_data_{NZ_SOURCE}.png",
        )
        gen_fitter.plot_paper(
            model,
            mock_df=mock,
            z_mock_max=0.8,
            mock_maglim=21.25,
            photoz_df=photoz,
            photoz_area_deg2=WAVES_N_AREA_DEG2,
            filename=f"nz_vs_data_paper_{NZ_SOURCE}",   # saves .pdf and .png
        )
        gen_fitter.plot_paper_shape(
             model,
             mock_df=mock,
             z_mock_max=0.8,
             mock_maglim=21.25,
             photoz_df=photoz,
             norm_zmax=0.8,          # common range: everything on the same footing
             z_plot_max=1.2,
             filename=f"nz_shape_paper_{NZ_SOURCE}",
         )

     # mock left out -> true unit-area n(z) over the full plotted range
        gen_fitter.plot_paper_shape(
            model, photoz_df=photoz, z_plot_max=1.2,
            filename=f"nz_shape_paper_photoz_only_{NZ_SOURCE}",
        )
