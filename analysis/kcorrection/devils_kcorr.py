"""
Derive a VISTA Z-band K(z) relation from DEVILS multi-band photometry
using kcorrect (blanton144/kcorrect, python package v5.x).

Pipeline:
  0. Register filter response curves (VISTA Z + VST/VISTA input bands)
  1. Load & merge photometry + redshift catalogues
  2. Build maggies / inverse-variance arrays for the fitting bands
  3. Fit NMF template coefficients per galaxy (kcorrect.fit_coeffs)
  4. Evaluate K_VISTA_Z at each galaxy's own z AND on a redshift grid
     (0 -> 1.5), via the built-in Kcorrect.kcorrect() method
  5. Fit low-order polynomial K(z) relations (GAMA-style, Loveday+12),
     globally and in bins of observed colour

WHAT THE OUTPUT SHOULD LOOK LIKE (sanity expectations, verified against
the kcorrect v5 default templates):
  - The population median K_Z(z) is small (|K| < ~0.2) out to z ~ 1.
    A 0.88 um band samples rest-frame 8800 -> 4400 A over 0 < z < 1,
    a smooth stretch of galaxy SEDs; the 4000 A break only enters the
    band at z ~ 1.2, which is where the median turns upward. Even
    CMZ2010's LRG polynomial gives K_z ~ +0.3 at z = 0.5 (their
    validity limit), and LRGs are the reddest / largest-K population.
  - A dip/wiggle at z ~ 0.25-0.42 is REAL: the Halpha+[NII]+[SII]
    complex (6560-6730 A rest) transits the Z bandpass there, boosting
    the observed flux of star-forming galaxies. A smooth polynomial
    cannot capture it; see HALPHA_Z_RANGE below for options.

ASSUMPTIONS YOU MUST VERIFY:
  - FLUX UNITS: gkv-style ProFound catalogues (GAMA gkv, DEVILS/WAVES)
    are normally in JANSKY. Set FLUX_UNIT below accordingly. Note the
    overall flux scale cancels in K-corrections (they are flux ratios
    of the same SED), so a wrong scale does NOT change K(z) -- but it
    corrupts absolute quantities (kc.absmag, kc.derived stellar masses)
    by the full scale factor, so get it right anyway.
  - RESPONSE CURVES: kcorrect's native format is a pipe-delimited
    fixed_width table with columns 'lambda' and 'pass', with lambda in
    ANGSTROMS ("pass" = contribution to detector signal per photon).
    ESO/SVO throughput files are often in nm -- install_response_curve
    now hard-fails if the wavelengths look wrong.
  - Filter->response-curve mapping in BAND_DEFS: u/g/r/i curves are a
    best guess (KiDS/OmegaCAM-style VST) -- confirm against your
    catalogue's documentation.
"""

import os
import shutil
import numpy as np
import pandas as pd
import astropy.io.ascii
import astropy.units as u
from astropy.coordinates import SkyCoord
import matplotlib.pyplot as plt

import kcorrect
import kcorrect.kcorrect as kck

# --- repo paths: figures -> plots/kcorrection/, small outputs -> results/kcorrection/,
# local data/caches -> $WAVES_DATA (default: <repo>/data, git-ignored)
import os
from pathlib import Path
_HERE = Path(globals().get('__file__', Path.cwd() / '_')).resolve().parent
REPO_DIR = next((p for p in (_HERE, *_HERE.parents) if (p / '.git').exists()), _HERE)
PLOT_DIR = REPO_DIR / 'plots' / 'kcorrection'
RESULTS_DIR = REPO_DIR / 'results' / 'kcorrection'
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

RESPONSES_DIR = os.path.join(kcorrect.KCORRECT_DIR, "data", "responses")

# Redshift window over which Halpha+[NII]+[SII] (6560-6730 A rest)
# sits inside a ~8200-9350 A Z bandpass. Adjust to your exact curve:
# (lam_blue_edge/6730 - 1, lam_red_edge/6560 - 1).
HALPHA_Z_RANGE = (0.22, 0.43)

# ---------------------------------------------------------------------
# 0. Register filter curves
# ---------------------------------------------------------------------

def install_response_curve(name, source_path,
                           lambda_range_angstrom=(2500.0, 60000.0)):
    """
    Copy a response curve into kcorrect's responses directory under the
    name kcorrect expects. The .dat files must already be in kcorrect's
    native format (pipe-delimited fixed_width, columns 'lambda' and
    'pass'); we parse-check them so a malformed file fails loudly here
    rather than inside a fit later.

    kcorrect requires lambda in ANGSTROMS. ESO/SVO files are often in
    nm (or um), in which case kcorrect would silently place your
    "Z band" in the far-UV (or X-ray) and every K-correction would be
    garbage -- so we hard-fail if the median wavelength is outside a
    plausible optical/NIR Angstrom range.
    """
    tab = astropy.io.ascii.read(source_path, format="fixed_width")
    assert {"lambda", "pass"}.issubset(tab.colnames), (
        f"{source_path} must have 'lambda' and 'pass' columns, "
        f"found {tab.colnames}")

    lam = np.asarray(tab["lambda"], dtype=float)
    med = np.median(lam)
    assert lambda_range_angstrom[0] < med < lambda_range_angstrom[1], (
        f"{source_path}: median lambda = {med:.1f}. kcorrect expects "
        f"ANGSTROMS; this looks like nm or um. Convert the file first.")
    assert np.all(np.diff(lam) > 0), f"{source_path}: lambda not increasing"
    assert np.all(np.asarray(tab["pass"], dtype=float) >= 0), (
        f"{source_path}: negative transmission values")

    outpath = os.path.join(RESPONSES_DIR, f"{name}.dat")
    shutil.copy(source_path, outpath)
    return outpath


def register_project_responses(vista_z_path, y_path=None, j_path=None,
                               h_path=None, ks_path=None,
                               vst_u_path=None, vst_g_path=None,
                               vst_r_path=None, vst_i_path=None):
    """
    Call once at the top of the driver script. Only vista_z_path is
    required for the K-correction *output* band; the others are needed
    only if used as *input* fitting bands in BAND_DEFS.
    """
    install_response_curve("VISTA_Z", vista_z_path)
    for path, name in [(y_path, "VISTA_Y"), (j_path, "VISTA_J"),
                       (h_path, "VISTA_H"), (ks_path, "VISTA_Ks"),
                       (vst_u_path, "VST_u"), (vst_g_path, "VST_g"),
                       (vst_r_path, "VST_r"), (vst_i_path, "VST_i")]:
        if path is not None:
            install_response_curve(name, path)


def crosscheck_vista_z_curve(redshift_range=(0.0, 1.5)):
    """
    Optional sanity check: kcorrect ships UKIRT WFCAM Z curves
    ('ukirt_wfcam_Z', 'wfcam_Z'), which sit at ~0.88 um like VISTA Z.
    K(z) evaluated through your registered VISTA_Z curve for each of
    the 5 default templates should agree with WFCAM Z to a few
    hundredths of a mag. Large differences => your curve file is wrong
    (units, ordering, or content).
    """
    for resp_name in ["VISTA_Z", "ukirt_wfcam_Z"]:
        kc = kck.Kcorrect(responses=[resp_name], responses_out=[resp_name],
                          responses_map=[resp_name],
                          redshift_range=list(redshift_range))
        ntpl = np.array(kc.Amatrix(0.0)).shape[-1]
        for i in range(ntpl):
            c = np.zeros(ntpl, dtype=np.float32)
            c[i] = 1.0
            k05 = kc.kcorrect(redshift=np.float32(0.5), coeffs=c)[0]
            k10 = kc.kcorrect(redshift=np.float32(1.0), coeffs=c)[0]
            print(f"{resp_name:>14s} template {i}: "
                  f"K(0.5)={k05:+.3f}  K(1.0)={k10:+.3f}")


# ---------------------------------------------------------------------
# gkv-style (ProFound) photometry catalogue: column "stem" -> response
# curve name. flux/err columns are named flux_{stem}c / flux_err_{stem}c
# (colour-matched aperture) or flux_{stem}t / flux_err_{stem}t (total).
# NOTE: the Ks-band flux columns use stem "K" (flux_Kc) even though the
# corresponding mag columns are named mag_Ksc/mag_Kst -- that's a
# genuine inconsistency in the catalogue naming, not a typo here.
# ---------------------------------------------------------------------
BAND_DEFS = [
    ("u", "VST_u"),
    ("g", "VST_g"),
    ("r", "VST_r"),
    ("i", "VST_i"),
    ("Z", "VISTA_Z"),           # real observed VISTA Z, input + output band
    ("Y", "VISTA_Y"),
    ("J", "VISTA_J"),
    ("H", "VISTA_H"),
    ("K", "VISTA_Ks"),          # flux column stem is "K", filter is Ks
]

# Flux unit of the catalogue's flux_* columns -> conversion to maggies.
# gkv-style ProFound catalogues are normally in Jy: CONFIRM in your
# data release notes. (Scale cancels in K(z) but NOT in absmag/masses.)
FLUX_UNIT = "Jy"
MAGGIES_PER_UNIT = {
    "Jy": 1.0 / 3631.0,
    "uJy": 1.0e-6 / 3631.0,
    "nanomaggy": 1.0e-9,
}

# ---------------------------------------------------------------------
# 1. Load photometry (parquet, gkv-style) & cross-match to redshifts
# ---------------------------------------------------------------------

def load_photometry(parquet_path):
    return pd.read_parquet(parquet_path)


def crossmatch_to_redshifts(phot_df, redshift_csv, max_sep_arcsec=1.0,
                            phot_ra_col="RAcen", phot_dec_col="Deccen",
                            z_ra_col="RAcen", z_dec_col="DECcen"):
    """
    Cross-match the photometry catalogue (RA/Dec in deg) to the DEVILS
    redshift catalogue and attach zBest/zBestSource/zBestType.

    max_sep_arcsec: 1 arcsec is a reasonable starting point for
    well-calibrated optical/NIR astrometry -- check the sep_arcsec
    distribution afterwards.
    """
    zcat = pd.read_csv(redshift_csv)

    phot_coords = SkyCoord(ra=phot_df[phot_ra_col].values * u.deg,
                           dec=phot_df[phot_dec_col].values * u.deg)
    z_coords = SkyCoord(ra=zcat[z_ra_col].values * u.deg,
                        dec=zcat[z_dec_col].values * u.deg)

    idx, sep2d, _ = phot_coords.match_to_catalog_sky(z_coords)
    good = sep2d.arcsec < max_sep_arcsec

    matched = phot_df.loc[good].reset_index(drop=True).copy()
    matched_z = zcat.iloc[idx[good]].reset_index(drop=True)

    matched["zBest"] = matched_z["zBest"].values
    matched["zBestSource"] = matched_z["zBestSource"].values
    matched["zBestType"] = matched_z["zBestType"].values
    matched["sep_arcsec"] = sep2d.arcsec[good]

    print(f"{good.sum()} / {len(phot_df)} photometry rows matched within "
          f"{max_sep_arcsec} arcsec (median sep = "
          f"{np.median(matched['sep_arcsec']):.3f} arcsec)")
    return matched


def apply_quality_cuts(df):
    """
    Basic quality cuts. VERIFY the polarity of mask/starmask/ghostmask
    against your catalogue's documentation before trusting these --
    different pipelines use 0/1 in opposite senses.
    """
    df = df[df["class"] == "galaxy"]
    if "duplicate" in df.columns:
        df = df[df["duplicate"] == 0]
    df = df[(df["zBest"] > 0) & (df["zBest"] < 1.5)
            & (df["zBestType"] == "spec")]
    # Uncomment / adjust once you've confirmed the flag polarity:
    # df = df[df["starmask"] == 0]
    # df = df[df["ghostmask"] == 0]
    # df = df[df["mask"] == 0]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------
# 2. Build maggies / ivar arrays
# ---------------------------------------------------------------------

def build_maggies(df, band_defs, flux_type="c", flux_unit=FLUX_UNIT):
    """
    flux_type: 'c' uses the colour-matched-aperture fluxes
    (flux_{stem}c), the right choice for SED *shape* fitting since it's
    the same aperture definition across bands. 't' (total/Kron-like)
    mixes aperture definitions across bands and will bias colours.

    Conversions are done in float64 and cast to float32 at the end, so
    intermediate ivar values can't overflow float32.
    """
    scale = MAGGIES_PER_UNIT[flux_unit]
    responses = [resp for _, resp in band_defs]
    n = len(df)
    nb = len(responses)
    maggies = np.zeros((n, nb), dtype=np.float64)
    ivar = np.zeros((n, nb), dtype=np.float64)

    for j, (stem, resp) in enumerate(band_defs):
        fcol = f"flux_{stem}{flux_type}"
        ecol = f"flux_err_{stem}{flux_type}"

        flux = pd.to_numeric(df[fcol], errors="coerce").values * scale
        ferr = pd.to_numeric(df[ecol], errors="coerce").values * scale

        maggies[:, j] = np.nan_to_num(flux, nan=0.0)
        good = np.isfinite(flux) & np.isfinite(ferr) & (ferr > 0)
        ivar[good, j] = 1.0 / ferr[good] ** 2

    return responses, maggies.astype(np.float32), ivar.astype(np.float32)


# ---------------------------------------------------------------------
# 3. Fit kcorrect templates
# ---------------------------------------------------------------------

def fit_templates(responses, maggies, ivar, redshift):
    # VISTA_Z is a genuine input band (BAND_DEFS includes "Z"), so
    # responses_map points straight at it: Kcorrect.kcorrect() then
    # returns exactly K = m_Z,obs(z) - m_Z,rest(0).
    kc = kck.Kcorrect(
        responses=responses,
        responses_out=["VISTA_Z"],
        responses_map=["VISTA_Z"],
        redshift_range=[0.0, 1.5],
    )
    coeffs = kc.fit_coeffs(redshift=redshift.astype(np.float32),
                           maggies=maggies, ivar=ivar)
    nfail = int((coeffs.sum(axis=-1) <= 0).sum())
    if nfail:
        print(f"WARNING: {nfail} galaxies have all-zero coefficients "
              f"(failed fits); their K values will be NaN")
    return kc, coeffs


# ---------------------------------------------------------------------
# 4. K(z) for VISTA Z via the built-in method
#    (kc.kcorrect internally computes -2.5*log10(m_obs(z)/m_rest(0)),
#     identical to the previous hand-rolled reconstruct_out ratio, but
#     with the package's own zero-coefficient handling.)
# ---------------------------------------------------------------------

def kz_at_own_redshift(kc, coeffs, redshift):
    """K-correction each galaxy would have, evaluated at its own z."""
    k = kc.kcorrect(redshift=redshift.astype(np.float32),
                    coeffs=coeffs)[:, 0].astype(np.float32)
    k[coeffs.sum(axis=-1) <= 0] = np.nan   # kcorrect returns 0 for these
    return k


def kz_on_grid(kc, coeffs, zgrid):
    """
    Evaluate K_VISTA_Z(z) for every galaxy's best-fit SED across a
    common redshift grid -- this is what gets binned/fitted into a
    population K(z) relation usable beyond each galaxy's observed z.
    """
    n = coeffs.shape[0]
    bad = coeffs.sum(axis=-1) <= 0
    K = np.full((n, len(zgrid)), np.nan, dtype=np.float32)
    for iz, z in enumerate(zgrid):
        k = kc.kcorrect(redshift=np.full(n, z, dtype=np.float32),
                        coeffs=coeffs)[:, 0]
        k[bad] = np.nan
        K[:, iz] = k
    return K


# ---------------------------------------------------------------------
# 5. Population K(z) polynomials (GAMA-style, Loveday+2012, z0 = 0.1)
# ---------------------------------------------------------------------

def fit_population_kz(zgrid, K, z0=0.1, order=4, zmax_fit=1.2,
                      exclude_z_range=None):
    """
    Fit a polynomial in (z - z0) to the population-median K(z).

    zmax_fit: cap the fit range (default 1.2). Above z ~ 1.3 the
    reconstructed SEDs extrapolate rest-frame near-UV constrained only
    by the u band, so the top of the grid is untrustworthy.

    exclude_z_range: optional (zlo, zhi) window to mask from the fit,
    e.g. HALPHA_Z_RANGE. The Halpha dip at z ~ 0.25-0.42 is a real
    spectral feature that a smooth polynomial cannot follow; masking it
    yields the smooth continuum relation, keeping it splits the
    difference. Either is defensible -- just state which you did. If
    you need per-galaxy accuracy inside that window, use the
    colour-binned relations below (star-forming galaxies carry the dip).
    """
    med = np.nanmedian(K, axis=0)
    p16 = np.nanpercentile(K, 16, axis=0)
    p84 = np.nanpercentile(K, 84, axis=0)

    use = np.isfinite(med) & (zgrid <= zmax_fit)
    if exclude_z_range is not None:
        zlo, zhi = exclude_z_range
        use &= ~((zgrid > zlo) & (zgrid < zhi))
    coeffs_poly = np.polyfit(zgrid[use] - z0, med[use], order)
    return coeffs_poly, med, p16, p84


def observed_colour(df, blue_stem="g", red_stem="i", flux_type="c"):
    """Observed AB colour (e.g. g - i) from the catalogue fluxes."""
    fb = pd.to_numeric(df[f"flux_{blue_stem}{flux_type}"],
                       errors="coerce").values
    fr = pd.to_numeric(df[f"flux_{red_stem}{flux_type}"],
                       errors="coerce").values
    colour = np.full(len(df), np.nan)
    ok = np.isfinite(fb) & np.isfinite(fr) & (fb > 0) & (fr > 0)
    colour[ok] = -2.5 * np.log10(fb[ok] / fr[ok])
    return colour


def fit_population_kz_by_colour(zgrid, K, colour, colour_edges=None,
                                z0=0.1, order=4, zmax_fit=1.2):
    """
    GAMA-style refinement: K(z) relations in bins of one observed
    colour (cf. Loveday et al. 2012; Chilingarian et al. 2010 show one
    colour + redshift captures most of the SED dependence). This
    shrinks the huge 16-84 spread of the global relation and lets the
    red bins carry their larger K while blue bins carry the Halpha dip.

    Returns dict: {(clo, chi): (poly_coeffs, median_track, ngal)}.
    """
    if colour_edges is None:
        finite = colour[np.isfinite(colour)]
        colour_edges = np.nanpercentile(finite, [0, 25, 50, 75, 100])
    results = {}
    use_z = zgrid <= zmax_fit
    for clo, chi in zip(colour_edges[:-1], colour_edges[1:]):
        sel = np.isfinite(colour) & (colour >= clo) & (colour < chi)
        if sel.sum() < 50:
            continue
        med = np.nanmedian(K[sel], axis=0)
        ok = use_z & np.isfinite(med)
        poly = np.polyfit(zgrid[ok] - z0, med[ok], order)
        results[(float(clo), float(chi))] = (poly, med, int(sel.sum()))
    return results


def evaluate_poly_kz(coeffs_poly, z, z0=0.1):
    return np.polyval(coeffs_poly, z - z0)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

if __name__ == "__main__":
    PHOTOM_PARQUET = "/Users/sp624AA/Downloads/waves_data/WD10_d2m3p5f1.parquet"    # <-- EDIT
    REDSHIFT_CSV = "/Users/sp624AA/Downloads/devils/devils/D10MasterRedshifts.csv"  # <-- EDIT

    #register_project_responses(
    #    vista_z_path="/Users/sp624AA/Downloads/kcorrect_waves_response_curves/vista_z.dat",  # <-- EDIT
    #    y_path="/Users/sp624AA/Downloads/kcorrect_waves_response_curves/vista_y.dat",
    #    j_path="/Users/sp624AA/Downloads/kcorrect_waves_response_curves/vista_j.dat",
    #    h_path="/Users/sp624AA/Downloads/kcorrect_waves_response_curves/vista_h.dat",
    #    ks_path="/Users/sp624AA/Downloads/kcorrect_waves_response_curves/vista_k.dat",
    #    vst_u_path="/Users/sp624AA/Downloads/kcorrect_waves_response_curves/vst_u.dat",
    #    vst_g_path="/Users/sp624AA/Downloads/kcorrect_waves_response_curves/vst_g.dat",
    #    vst_r_path="/Users/sp624AA/Downloads/kcorrect_waves_response_curves/vst_r.dat",
    #    vst_i_path="/Users/sp624AA/Downloads/kcorrect_waves_response_curves/vst_i.dat",
    #)

    # Optional one-off check that the registered VISTA_Z curve behaves
    # like the shipped WFCAM Z curve (same ~0.88 um wavelength range):
    # crosscheck_vista_z_curve()

    phot = load_photometry(PHOTOM_PARQUET)
    matched = crossmatch_to_redshifts(phot, REDSHIFT_CSV, max_sep_arcsec=1.0)
    df = apply_quality_cuts(matched)
    print(f"{len(df)} galaxies after cross-match + quality cuts")

    responses, maggies, ivar = build_maggies(df, BAND_DEFS, flux_type="c")
    redshift = df["zBest"].values.astype(np.float32)

    kc, coeffs = fit_templates(responses, maggies, ivar, redshift)

    # sanity check: K at each galaxy's own redshift
    k_own = kz_at_own_redshift(kc, coeffs, redshift)
    print("Median K_VISTA_Z at own z:", np.nanmedian(k_own))

    # population K(z) grid, 0 -> 1.5 (polynomials fitted to z <= 1.2)
    zgrid = np.linspace(0.0, 1.5, 201).astype(np.float32)
    K = kz_on_grid(kc, coeffs, zgrid)

    # Global relation. Set exclude_z_range=HALPHA_Z_RANGE for the
    # smooth continuum version, or None to average over the dip.
    poly_coeffs, med, p16, p84 = fit_population_kz(
        zgrid, K, z0=0.1, order=4, zmax_fit=1.2,
        exclude_z_range=HALPHA_Z_RANGE)
    print("Polynomial coefficients (highest order first), z0=0.1:")
    print(poly_coeffs)

    fit_vals = evaluate_poly_kz(poly_coeffs, zgrid, z0=0.1)
    infit = zgrid <= 1.2
    rms = np.sqrt(np.nanmean((fit_vals[infit] - med[infit]) ** 2))
    print(f"RMS of polynomial fit to median K(z) at z<=1.2: {rms:.4f} mag "
          f"(includes any masked Halpha window; cf. <=0.01 mag per-galaxy "
          f"in Loveday+12)")

    # colour-binned relations (recommended for actual use)
    colour = observed_colour(df, "g", "i")
    kz_by_colour = fit_population_kz_by_colour(zgrid, K, colour)
    for (clo, chi), (p, m, ngal) in kz_by_colour.items():
        print(f"g-i in [{clo:+.2f}, {chi:+.2f}): {ngal} gal, "
              f"K(0.5)={evaluate_poly_kz(p, 0.5):+.3f}, "
              f"K(1.0)={evaluate_poly_kz(p, 1.0):+.3f}")

    # plot
    fig, ax = plt.subplots(figsize=(6, 5))
    for i in range(0, K.shape[0], max(1, K.shape[0] // 2000)):
        ax.plot(zgrid, K[i, :], color="grey", alpha=0.05, lw=0.5)
    ax.plot(zgrid, med, color="C0", lw=2, label="median K(z)")
    ax.fill_between(zgrid, p16, p84, color="C0", alpha=0.2,
                    label="16-84 pct")
    ax.plot(zgrid[infit], fit_vals[infit], "k--", lw=1.5,
            label=f"poly fit (order {len(poly_coeffs)-1}, z0=0.1)")
    ax.axvspan(*HALPHA_Z_RANGE, color="red", alpha=0.07,
               label=r"H$\alpha$+[NII]/[SII] in band")
    for (clo, chi), (p, m, ngal) in kz_by_colour.items():
        ax.plot(zgrid[infit], evaluate_poly_kz(p, zgrid[infit]),
                lw=1, alpha=0.7,
                label=f"$g-i$ [{clo:.2f}, {chi:.2f})")
    ax.set_xlabel("redshift")
    ax.set_ylabel(r"$K_{\rm VISTA\,Z}(z)$")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(plot_path("vista_z_kcorrection.png"), dpi=150)
    print("Saved vista_z_kcorrection.png")

    np.savetxt(results_path("vista_z_kz_polynomial_coeffs.txt"), poly_coeffs,
               header="Highest-order-first polynomial coeffs for "
                      "K_VISTA_Z(z), evaluated as np.polyval(coeffs, "
                      "z - 0.1); fitted to z<=1.2 with the Halpha "
                      "window masked (see HALPHA_Z_RANGE)")