# %%
# ------------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------------
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from numba import njit, prange
from tqdm import tqdm
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().resolve().parent))  # notebooks run from their folder
from common.paths import DATA_DIR, topic_paths
from common.style import use_mnras_style, COL_W, PAGE_W, use_style1
PLOT_DIR, RESULTS_DIR, plot_path, results_path = topic_paths('detector_16')
use_style1()


CSV_PATH = "/Users/sp624AA/Downloads/waves_viking_SimonDrive.csv"
CHIP = 16                      # extension number of detector 16
BAND = "Z"
PIXEL_SCALE = 0.339 / 3600.0   # VIRCAM plate scale, degrees per pixel
NX = NY = 2048                 # fallback chip size if naxis1/2 are missing


# ----------------------------------------------------------------------
# Load the chip table and build detector-16 footprints (in memory only)
# ----------------------------------------------------------------------
def load_chip_table(csv_path=CSV_PATH, chip=CHIP, band=BAND):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}

    def col(name):
        if name.lower() not in lower:
            raise KeyError(f"{csv_path} has no column {name!r}; "
                           f"found {list(df.columns)}")
        return lower[name.lower()]

    n_all = len(df)
    df = df[df[col("filter")].astype(str).str.strip() == band]
    n_band = len(df)
    df = df[pd.to_numeric(df[col("extension")], errors="coerce") == chip]
    print(f"{n_all} rows in {csv_path} -> {n_band} in {band} band "
          f"-> {len(df)} chip-{chip} rows")
    if df.empty:
        raise RuntimeError(f"No rows left after filtering to {band} band, "
                           f"extension == {chip}")

    out = pd.DataFrame({
        "mask_id":  df[col("filename")].astype(str).values,
        "ra_chip":  df[col("rachip")].astype(float).values,
        "dec_chip": df[col("decchip")].astype(float).values,
        "naxis1":   pd.to_numeric(df[col("naxis1")], errors="coerce").fillna(NX).astype(float).values,
        "naxis2":   pd.to_numeric(df[col("naxis2")], errors="coerce").fillna(NY).astype(float).values,
    })
    n_dup = out["mask_id"].duplicated().sum()
    if n_dup:
        print(f"  warning: {n_dup} duplicated filenames -- keeping first of each")
        out = out[~out["mask_id"].duplicated()]
    return out.reset_index(drop=True)


def chip_footprints(chips, pixel_scale=PIXEL_SCALE):
    ra_c = chips["ra_chip"].values
    dec_c = chips["dec_chip"].values
    half_h = chips["naxis2"].values * pixel_scale / 2.0
    cosdec = np.cos(np.deg2rad(dec_c))
    cosdec = np.where(np.abs(cosdec) < 1e-8, 1e-8, cosdec)
    half_w = chips["naxis1"].values * pixel_scale / 2.0 / cosdec

    ra_min = (ra_c - half_w) % 360.0
    ra_max = (ra_c + half_w) % 360.0
    dec_min = dec_c - half_h
    dec_max = dec_c + half_h

    return [{"ra_min": float(ra_min[i]), "ra_max": float(ra_max[i]),
             "dec_min": float(dec_min[i]), "dec_max": float(dec_max[i])}
            for i in range(len(chips))]


masks_all = chip_footprints(load_chip_table())
print(f"{len(masks_all)} chip-{CHIP} footprints built")

def circular_mean_deg(ra_deg):
    rad = np.deg2rad(ra_deg)
    return np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0


def unwrap_ra(ra_deg, ref):
    ra_deg = np.asarray(ra_deg, dtype=np.float64)
    return ((ra_deg - ref + 180.0) % 360.0) - 180.0 + ref


def build_pawprint_regions(masks, min_frames=2):
    n = len(masks)
    ra_min = np.array([m['ra_min'] for m in masks])
    ra_max = np.array([m['ra_max'] for m in masks])
    dec_min = np.array([m['dec_min'] for m in masks])
    dec_max = np.array([m['dec_max'] for m in masks])
    ra_c = (ra_min + ra_max) / 2
    dec_c = (dec_min + dec_max) / 2
    width = ra_max - ra_min
    height = dec_max - dec_min

    cosdec0 = np.cos(np.deg2rad(np.median(dec_c)))
    x = ra_c * cosdec0
    y = dec_c
    tree = cKDTree(np.column_stack([x, y]))
    search_radius = 1.5 * max(width.max(), height.max())

    rows, cols = [], []
    for i in tqdm(range(n), desc="Finding overlapping chip-16 pairs"):
        for j in tree.query_ball_point([x[i], y[i]], r=search_radius):
            if j <= i:
                continue
            overlap_x = (ra_min[i] < ra_max[j] and ra_min[j] < ra_max[i])
            overlap_y = dec_min[i] < dec_max[j] and dec_min[j] < dec_max[i]
            if overlap_x and overlap_y:
                rows += [i, j]; cols += [j, i]

    adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    n_components, labels = connected_components(adj, directed=False)

    regions = []
    for comp_id in range(n_components):
        members = np.where(labels == comp_id)[0]
        if len(members) < min_frames:
            continue
        regions.append({
            "ra_min": ra_min[members].min(), "ra_max": ra_max[members].max(),
            "dec_min": dec_min[members].min(), "dec_max": dec_max[members].max(),
            "n_frames": len(members),
        })
    print(f"{n_components} components -> {len(regions)} regions kept (>= {min_frames} frames)")
    return regions


@njit(parallel=True, fastmath=True)
def _count_in_regions(ra, dec, ra_min_arr, ra_max_arr, dec_min_arr, dec_max_arr, extent_factor):
    n_regions = ra_min_arr.shape[0]
    n_sources = ra.shape[0]
    counts = np.zeros(n_regions, dtype=np.int64)
    for i in prange(n_regions):
        width = ra_max_arr[i] - ra_min_arr[i]
        height = dec_max_arr[i] - dec_min_arr[i]
        ra_c = (ra_min_arr[i] + ra_max_arr[i]) / 2.0
        dec_c = (dec_min_arr[i] + dec_max_arr[i]) / 2.0
        half_w = width * extent_factor / 2.0
        half_h = height * extent_factor / 2.0
        c = 0
        for j in range(n_sources):
            dra = ((ra[j] - ra_c + 180.0) % 360.0) - 180.0
            ddec = dec[j] - dec_c
            if abs(dra) <= half_w and abs(ddec) <= half_h:
                c += 1
        counts[i] = c
    return counts


@njit(parallel=True, fastmath=True)
def _fill_offsets_normalized(ra, dec, ra_min_arr, ra_max_arr, dec_min_arr, dec_max_arr,
                             starts, dra_out, ddec_out, extent_factor):
    n_regions = ra_min_arr.shape[0]
    n_sources = ra.shape[0]
    for i in prange(n_regions):
        width = ra_max_arr[i] - ra_min_arr[i]
        height = dec_max_arr[i] - dec_min_arr[i]
        ra_c = (ra_min_arr[i] + ra_max_arr[i]) / 2.0
        dec_c = (dec_min_arr[i] + dec_max_arr[i]) / 2.0
        half_w = width * extent_factor / 2.0
        half_h = height * extent_factor / 2.0
        pos = starts[i]
        for j in range(n_sources):
            dra = ((ra[j] - ra_c + 180.0) % 360.0) - 180.0
            ddec = dec[j] - dec_c
            if abs(dra) <= half_w and abs(ddec) <= half_h:
                dra_out[pos] = dra / width
                ddec_out[pos] = ddec / height
                pos += 1


def stack_offsets_numba(ra, dec, regions, extent_factor=2.0, batch_size=50):
    ra = np.ascontiguousarray(ra, dtype=np.float64)
    dec = np.ascontiguousarray(dec, dtype=np.float64)
    ra_min_arr = np.array([r['ra_min'] for r in regions], dtype=np.float64)
    ra_max_arr = np.array([r['ra_max'] for r in regions], dtype=np.float64)
    dec_min_arr = np.array([r['dec_min'] for r in regions], dtype=np.float64)
    dec_max_arr = np.array([r['dec_max'] for r in regions], dtype=np.float64)

    n_regions = len(regions)
    edges = list(range(0, n_regions, batch_size)) + [n_regions]

    counts = np.empty(n_regions, dtype=np.int64)
    for b in tqdm(range(len(edges) - 1), desc="Counting sources per region"):
        lo, hi = edges[b], edges[b + 1]
        counts[lo:hi] = _count_in_regions(
            ra, dec, ra_min_arr[lo:hi], ra_max_arr[lo:hi],
            dec_min_arr[lo:hi], dec_max_arr[lo:hi], extent_factor)

    starts = np.zeros(n_regions, dtype=np.int64)
    starts[1:] = np.cumsum(counts)[:-1]
    total = counts.sum()
    dra_out = np.empty(total, dtype=np.float64)
    ddec_out = np.empty(total, dtype=np.float64)

    for b in tqdm(range(len(edges) - 1), desc="Collecting offsets"):
        lo, hi = edges[b], edges[b + 1]
        batch_starts = starts[lo:hi] - starts[lo]
        batch_total = int(counts[lo:hi].sum())
        bd = np.empty(batch_total, dtype=np.float64)
        bdd = np.empty(batch_total, dtype=np.float64)
        _fill_offsets_normalized(
            ra, dec, ra_min_arr[lo:hi], ra_max_arr[lo:hi],
            dec_min_arr[lo:hi], dec_max_arr[lo:hi],
            batch_starts, bd, bdd, extent_factor)
        dra_out[starts[lo]:starts[lo] + batch_total] = bd
        ddec_out[starts[lo]:starts[lo] + batch_total] = bdd

    return dra_out, ddec_out


def load_field(cat_path, region_filter, require_unmasked):
    cat = pd.read_parquet(cat_path)
    keep = (cat['starmask'] == 0) & (cat['duplicate'] == 0) & (cat['class'] != 'artefact')
    if require_unmasked:
        keep &= (cat['mask'] == 0)
    cat = cat[keep]
    cat = cat[(cat['mag_Zt'] > 20) & (cat['mag_Zt'] < 21)]

    ra_raw = cat['RAmax'].values.astype(np.float64)
    dec = cat['Decmax'].values.astype(np.float64)

    masks_raw = [m for m in masks_all if region_filter(m)]
    mask_ra = np.array([m['ra_min'] for m in masks_raw] + [m['ra_max'] for m in masks_raw])
    ra_ref = circular_mean_deg(np.concatenate([ra_raw, mask_ra]))

    ra = unwrap_ra(ra_raw, ra_ref)
    masks = []
    for m in masks_raw:
        lo = unwrap_ra(np.array([m['ra_min']]), ra_ref)[0]
        hi = unwrap_ra(np.array([m['ra_max']]), ra_ref)[0]
        if lo > hi:
            lo, hi = hi, lo
        masks.append({**m, "ra_min": lo, "ra_max": hi})
    print(f"{len(masks)} chip-16 masks, {len(ra)} sources")

    return ra, dec, masks, build_pawprint_regions(masks, min_frames=2)


def plot_stack(H, extent, fname):
    # Colour by log10(rho / rho_bar), rho_bar = mean count over all bins of the
    # stack (bins have equal area). Symmetric limits so 0 (mean density) is white.
    rho_bar = H.mean()
    with np.errstate(divide='ignore'):
        log_rho = np.log10(H / rho_bar)
    finite = np.isfinite(log_rho)
    vmax = np.abs(log_rho[finite]).max() if finite.any() else 1.0
    log_rho = np.ma.masked_invalid(log_rho)      # empty bins drawn grey
    cmap = plt.get_cmap('seismic').copy()
    cmap.set_bad('0.6')
    lim = (extent[0], extent[1])

    # Same style as the ghost stacks in stacked_masks/masks.ipynb: MNRAS rc
    # settings, column width, seismic map and the same colour bar. rc_context
    # keeps the style1 settings used by the footprint plots unchanged.
    with plt.rc_context():
        use_mnras_style()
        fig, ax = plt.subplots(figsize=(COL_W, 0.85 * COL_W), layout='constrained')
        im = ax.pcolormesh(np.linspace(*lim, H.shape[0] + 1),
                           np.linspace(extent[2], extent[3], H.shape[1] + 1),
                           log_rho.T, cmap=cmap, shading='flat',
                           vmin=-vmax, vmax=vmax, rasterized=True)
        # chip placement (the stacked detector-16 region) as a red rectangle
        ax.add_patch(Rectangle((-0.5, -0.5), 1.0, 1.0,
                               edgecolor='red', facecolor='none', linewidth=1.2))
        ax.set_xlabel(r'$\Delta{\rm RA} / {\rm RA}_{\rm Det16}$')
        ax.set_ylabel(r'$\Delta{\rm Dec} / {\rm Dec}_{\rm Det16}$')
        ax.set_xlim(lim)
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect('equal')
        fig.colorbar(im, ax=ax, label=r'$\log_{10}(\rho/\bar{\rho})$',
                     fraction=0.05, pad=0.03)
        plt.savefig(plot_path(fname), dpi=300, bbox_inches='tight')
        plt.show()


def plot_footprint(ra, dec, masks, fname, figsize=(20, 3.5)):
    # Fields are ~80 deg in RA by ~8 deg in Dec, so use a wide, short figure.
    # Equal aspect is kept so the geometry on the sky isn't distorted.
    fig, ax = plt.subplots(figsize=figsize)
    ax.hexbin(ra, dec, gridsize=300, mincnt=1, cmap='Greys', bins='log')
    for m in masks:
        ax.add_patch(Rectangle((m['ra_min'], m['dec_min']),
                               m['ra_max'] - m['ra_min'], m['dec_max'] - m['dec_min'],
                               edgecolor='red', facecolor='none', linewidth=0.5, alpha=0.8))
    if 's_' in fname:
        ax.set_xlim(-30, 51.6)
        ax.set_ylim(-35.6, -27)
    else:
        ax.set_xlim(157.25, 225)
        ax.set_ylim(-3.95, 3.95)
    ax.set_xlabel('RA (deg)')
    ax.set_ylabel('Dec (deg)')
    ax.invert_xaxis()
    ax.set_aspect('equal')
    plt.savefig(plot_path(fname), dpi=300, bbox_inches='tight')
    plt.show()


# %%
# ------------------------------------------------------------------
# Load both fields
# ------------------------------------------------------------------
DATA = '/Users/sp624AA/Downloads/waves_data/reduced_cats/'

ra_N, dec_N, masks_N, paw_N = load_field(
    DATA + 'WAVES_N_Z_2125_reduced.parquet',
    lambda m: m['dec_min'] > -10 and 150 < m['ra_min'] < 227,
    require_unmasked=False)

ra_S, dec_S, masks_S, paw_S = load_field(
    DATA + 'WAVES_S_Z_2125_reduced.parquet',
    lambda m: m['dec_min'] < -10,
    require_unmasked=True)

# ------------------------------------------------------------------
# Stacks: WWN, WWS and combined (same extent and bins for all three)
# ------------------------------------------------------------------
extent_factor = 3.0
half = extent_factor / 2.0
extent = [-half, half, -half, half]
hist_range = [[-half, half], [-half, half]]

dra_N, ddec_N = stack_offsets_numba(ra_N, dec_N, paw_N, extent_factor=extent_factor)
dra_S, ddec_S = stack_offsets_numba(ra_S, dec_S, paw_S, extent_factor=extent_factor)

H_N, _, _ = np.histogram2d(dra_N, ddec_N, bins=50, range=hist_range)
H_S, _, _ = np.histogram2d(dra_S, ddec_S, bins=50, range=hist_range)
H_all = H_N + H_S      # identical bins, so summing histograms == stacking offsets

# Suggested caption (WWN / WWS):
# \caption{Stacked surface density of sources with $20 < Z_{\rm VISTA} < 21$ in the
# WAVES-North (WAVES-South) field, in coordinates normalised to the bounding box of
# each VIKING detector-16 imaged region (red square). Offsets are in units of the
# region width (RA) and height (Dec), stacked over all regions; the colour scale
# shows $\log_{10}(\rho/\bar{\rho})$, where $\bar{\rho}$ is the mean density over
# the stack.}
#plot_stack(H_N, extent, "wwn_chip16_stacked_density.png")
#plot_stack(H_S, extent, "wws_chip16_stacked_density.png")

# Suggested caption (combined):
# \caption{As Fig.~\ref{fig:wwn_stack}, but stacking the WAVES-North and WAVES-South
# fields together, using the same normalisation and binning.}
plot_stack(H_all, extent, "waves_chip16_stacked_density_combined.png")

# ------------------------------------------------------------------
# Footprints
# ------------------------------------------------------------------
# Suggested caption:
# \caption{Sky footprint of the WAVES-North field. Greyscale shows source density
# (logarithmic scale) for $20 < Z_{\rm VISTA} < 21$. Red rectangles mark the individual
# VIKING detector-16 frames.}
plot_footprint(ra_N, dec_N, masks_N, "wwn_chip16_footprint.png")

# Suggested caption: As Fig.~\ref{fig:wwn_footprint}, but for WAVES-South. Right
# ascension is unwrapped across $0^\circ/360^\circ$, so values outside
# $[0^\circ, 360^\circ)$ correspond to $\alpha - 360^\circ$.
plot_footprint(ra_S, dec_S, masks_S, "wws_chip16_footprint.png")