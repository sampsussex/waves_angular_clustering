"""
Interactive footprint inspector for WAVES / VIKING chip-16 masks.

Drops all the stacked-density / normalized-offset code and instead gives you
a single matplotlib figure you can freely pan and zoom around in, with
toggleable layers, so you can visually hunt for irregularities (missing
chips, misaligned dithers, weird gaps, mask errors, etc).

RA wrap-around
--------------
Everything is plotted in an "unwrapped" RA coordinate that is continuous
across the 0/360 boundary: a reference RA is chosen from the circular mean
of the sources, and every RA is mapped onto the branch [ref - 180, ref + 180).
A field spanning e.g. 355 -> 5 deg is therefore drawn as -5 -> 5 rather than
being torn in half. The x tick *labels* are formatted back into [0, 360) so
the axis still reads in normal RA. Individual boxes that straddle RA=0 (and
so come out of the JSON with their min/max edges effectively swapped) are
repaired before use.

Controls
--------
- Standard matplotlib toolbar: magnifying glass = zoom-to-rect, the
  crossed-arrows icon = pan (click-drag), home icon = reset view.
- Scroll wheel: zoom in/out centred on the cursor (added on top of the
  default toolbar behaviour).
- Checkboxes (top-left): toggle sources / individual chip-16 frames /
  grouped pawprint outlines on and off independently, since with all three
  on at once dense regions get hard to read.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter
from matplotlib.widgets import CheckButtons
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

# --- repo paths: figures -> plots/detector_16/, small outputs -> results/detector_16/,
# local data/caches -> $WAVES_DATA (default: <repo>/data, git-ignored)
import os
from pathlib import Path
_HERE = Path(globals().get('__file__', Path.cwd() / '_')).resolve().parent
REPO_DIR = next((p for p in (_HERE, *_HERE.parents) if (p / '.git').exists()), _HERE)
PLOT_DIR = REPO_DIR / 'plots' / 'detector_16'
RESULTS_DIR = REPO_DIR / 'results' / 'detector_16'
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

# Aspect handling: "datalim" keeps the axes box exactly where the figure
# layout puts it and satisfies the equal aspect by padding the *data* limits
# instead, so nothing about the figure/axes geometry is forced. Switch to
# "box" if you'd rather the axes box shrink to fit the data.
ASPECT_ADJUSTABLE = "datalim"

# ------------------------------------------------------------------
# RA wrap helpers
# ------------------------------------------------------------------
def circmean_deg(angles):
    """Circular mean of angles in degrees, returned in [0, 360)."""
    a = np.deg2rad(np.asarray(angles, dtype=np.float64))
    return np.rad2deg(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360.0


def unwrap_ra(ra, ref):
    """Map RA (deg) onto the continuous branch centred on `ref`.

    Values may come back negative or > 360; that's the point -- they are
    plot coordinates, not catalogue coordinates. Use `% 360` to get back.
    """
    ra = np.asarray(ra, dtype=np.float64)
    return ref + ((ra - ref + 180.0) % 360.0) - 180.0


def unwrap_box_ra(ra_min, ra_max, ref):
    """Unwrap the RA edges of boxes, repairing any that straddle RA=0.

    A box that crosses the 0/360 boundary but was stored as
    (min(RA), max(RA)) in [0, 360) comes back with its edges effectively
    swapped -- e.g. a chip spanning 359.8 -> 0.2 is stored as
    ra_min=0.2, ra_max=359.8, an apparent width of 359.6 deg. Chip-16
    footprints are well under a degree across, so any apparent width
    > 180 deg is taken as a wrap artefact and inverted.
    """
    ra_min = np.asarray(ra_min, dtype=np.float64)
    ra_max = np.asarray(ra_max, dtype=np.float64)

    width = (ra_max - ra_min) % 360.0
    swapped = width > 180.0
    lo = np.where(swapped, ra_max, ra_min)
    width = np.where(swapped, 360.0 - width, width)

    lo = unwrap_ra(lo, ref)
    return lo, lo + width


def ra_tick_formatter(value, pos):
    """Show unwrapped plot coordinates as ordinary RA in [0, 360)."""
    v = value % 360.0
    return f"{v:.4f}".rstrip("0").rstrip(".")


# ------------------------------------------------------------------
# Load catalog
# ------------------------------------------------------------------
cat = pd.read_parquet(
    "/Users/sp624AA/Downloads/waves_data/reduced_cats/WAVES_N_Z_2125_reduced.parquet"
)
cat = cat[(cat["starmask"] == 0) & (cat["duplicate"] == 0) & (cat["class"] != "artefact") & (cat['mask'] == 0) & (cat["ghostmask"] == 0) & (cat["class"] == "galaxy") ]
cat = cat[(cat["mag_Zt"] > 20.5) & (cat["mag_Zt"] < 21.25)]

ra_raw = cat["RAmax"].values.astype(np.float64)
dec = cat["Decmax"].values.astype(np.float64)

# Reference RA for the unwrapped branch, from the circular mean of the
# sources so the field sits near the middle of the branch and never gets
# split by the 0/360 seam.
RA_REF = circmean_deg(ra_raw)
ra = unwrap_ra(ra_raw, RA_REF)

print(f"RA reference (branch centre): {RA_REF:.4f} deg")
print(f"Unwrapped source RA range: {ra.min():.4f} -> {ra.max():.4f} deg")
if ra.max() - ra.min() > 180.0:
    print(
        "WARNING: unwrapped RA span exceeds 180 deg -- the field is too big "
        "for a single branch and the unwrapping will not be meaningful."
    )
if ra_raw.max() - ra_raw.min() > 180.0:
    print("Field crosses RA = 0; plotting on the unwrapped branch.")

# ------------------------------------------------------------------
# Load region masks and filter to dec > -10
# ------------------------------------------------------------------
with open(DATA_DIR / "detector_16" / "viking_det16_masks_all.json") as f:
    masks = json.load(f)

masks = [m for m in masks if m["dec_min"] > -10]
masks = [m for m in masks if m["ra_min"] > 150]
masks = [m for m in masks if m["ra_min"] < 227]
print(f"{len(masks)} chip-16 masks remain after dec > -10 filter")

# Unwrap the mask RA edges onto the same branch as the sources. The original
# catalogue values are kept under *_wrapped in case you need them; everything
# downstream (grouping, plotting) uses the unwrapped ra_min/ra_max.
if masks:
    lo, hi = unwrap_box_ra(
        [m["ra_min"] for m in masks], [m["ra_max"] for m in masks], RA_REF
    )
    n_repaired = int(np.sum(hi - lo > 1.0))  # chips are << 1 deg wide
    for m, a, b in zip(masks, lo, hi):
        m["ra_min_wrapped"] = m["ra_min"]
        m["ra_max_wrapped"] = m["ra_max"]
        m["ra_min"] = float(a)
        m["ra_max"] = float(b)
    if n_repaired:
        print(f"{n_repaired} suspiciously wide mask(s) after unwrapping -- check these")


# ------------------------------------------------------------------
# Group overlapping chip-16 masks into continuous "pawprint" regions
# (kept only because it's a useful overlay for spotting irregularities,
# e.g. a pawprint made of the wrong number of frames)
#
# Inputs are already unwrapped, so plain interval overlap tests and a
# Euclidean KD-tree are valid -- no modular arithmetic needed here, and
# the search radius can no longer be blown up by a box that appears to
# span ~360 deg.
# ------------------------------------------------------------------
def build_pawprint_regions(masks, min_frames=2):
    n = len(masks)
    ra_min = np.array([m["ra_min"] for m in masks])
    ra_max = np.array([m["ra_max"] for m in masks])
    dec_min = np.array([m["dec_min"] for m in masks])
    dec_max = np.array([m["dec_max"] for m in masks])
    ra_c = (ra_min + ra_max) / 2
    dec_c = (dec_min + dec_max) / 2
    width = ra_max - ra_min
    height = dec_max - dec_min

    dec0 = np.median(dec_c)
    cosdec0 = np.cos(np.deg2rad(dec0))

    x = ra_c * cosdec0
    y = dec_c
    tree = cKDTree(np.column_stack([x, y]))

    search_radius = 1.5 * max(width.max(), height.max())

    rows, cols = [], []
    for i in tqdm(range(n), desc="Finding overlapping chip-16 pairs"):
        cand = tree.query_ball_point([x[i], y[i]], r=search_radius)
        for j in cand:
            if j <= i:
                continue
            ix0, ix1 = ra_min[i] * cosdec0, ra_max[i] * cosdec0
            jx0, jx1 = ra_min[j] * cosdec0, ra_max[j] * cosdec0
            overlap_x = ix0 < jx1 and jx0 < ix1
            overlap_y = dec_min[i] < dec_max[j] and dec_min[j] < dec_max[i]
            if overlap_x and overlap_y:
                rows.append(i)
                cols.append(j)
                rows.append(j)
                cols.append(i)

    adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    n_components, labels = connected_components(adj, directed=False)

    regions = []
    for comp_id in range(n_components):
        members = np.where(labels == comp_id)[0]
        if len(members) < min_frames:
            continue

        # No per-component unwrapping and no `% 360` on the way out: the
        # coordinates are already on a single continuous branch, and
        # re-wrapping here would tear any pawprint sitting on RA = 0.
        regions.append(
            {
                "ra_min": ra_min[members].min(),
                "ra_max": ra_max[members].max(),
                "dec_min": dec_min[members].min(),
                "dec_max": dec_max[members].max(),
                "n_frames": len(members),
            }
        )

    print(f"{n_components} connected components found")
    print(f"{len(regions)} pawprint regions kept (>= {min_frames} overlapping frames)")
    return regions


pawprints = build_pawprint_regions(masks, min_frames=2)


# ------------------------------------------------------------------
# Helpers: turn a list of {ra_min, ra_max, dec_min, dec_max} boxes into a
# single LineCollection instead of hundreds/thousands of individual
# Rectangle patches. This is what actually keeps pan/zoom smooth once you
# have many thousands of chip-16 frames on screen.
# ------------------------------------------------------------------
def boxes_to_segments(boxes):
    segs = []
    for b in boxes:
        x0, x1 = b["ra_min"], b["ra_max"]
        y0, y1 = b["dec_min"], b["dec_max"]
        # 4 edges of the rectangle as separate line segments
        segs.append([(x0, y0), (x1, y0)])
        segs.append([(x1, y0), (x1, y1)])
        segs.append([(x1, y1), (x0, y1)])
        segs.append([(x0, y1), (x0, y0)])
    return segs


# ------------------------------------------------------------------
# Interactive figure
#
# The aspect is equal but not *enforced* on the layout: with
# adjustable='datalim' the axes box keeps whatever size the figure layout
# gives it, and matplotlib satisfies the 1:1 scaling by expanding the view
# limits along whichever axis has slack. So the figure size is now just a
# free choice rather than something derived from the data's angular extent.
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 8))
plt.subplots_adjust(left=0.18)  # room for the checkboxes

# Sources as a rasterized scatter (rasterized=True keeps redraws fast
# during pan/zoom even with hundreds of thousands of points, while still
# saving cleanly to a vector-friendly PDF/SVG if you ever export)
sources_scatter = ax.scatter(
    ra, dec, s=1, c="0.3", alpha=0.3, rasterized=True, label="sources"
)

# Individual chip-16 frames (red)
chip_lc = LineCollection(
    boxes_to_segments(masks), colors="red", linewidths=0.4, alpha=0.5
)
ax.add_collection(chip_lc)

# Grouped pawprint outlines (black)
pawprint_lc = LineCollection(
    boxes_to_segments(pawprints), colors="black", linewidths=1.0, alpha=0.9
)
ax.add_collection(pawprint_lc)

ax.set_xlabel("RA (deg)")
ax.set_ylabel("Dec (deg)")
ax.set_title(
    "Footprint inspector: sources (grey), chip-16 frames (red), pawprints (black)\n"
    "scroll to zoom, drag to pan (toolbar), checkboxes to toggle layers"
)
ax.invert_xaxis()
ax.set_aspect("equal", adjustable=ASPECT_ADJUSTABLE)
ax.autoscale()

# Ticks read as real RA even though the underlying coordinate is unwrapped.
ax.xaxis.set_major_formatter(FuncFormatter(ra_tick_formatter))

# ...and so does the cursor readout in the toolbar.
ax.format_coord = lambda x, y: f"RA={x % 360:.5f}  Dec={y:.5f}"

# ------------------------------------------------------------------
# Layer toggle checkboxes
# ------------------------------------------------------------------
check_ax = fig.add_axes([0.02, 0.4, 0.13, 0.15])
labels = ["sources", "chip-16 frames", "pawprints"]
visibility = [True, True, True]
check = CheckButtons(check_ax, labels, visibility)


def toggle_layer(label):
    if label == "sources":
        sources_scatter.set_visible(not sources_scatter.get_visible())
    elif label == "chip-16 frames":
        chip_lc.set_visible(not chip_lc.get_visible())
    elif label == "pawprints":
        pawprint_lc.set_visible(not pawprint_lc.get_visible())
    fig.canvas.draw_idle()


check.on_clicked(toggle_layer)

# ------------------------------------------------------------------
# Scroll-to-zoom (centred on cursor), on top of the default toolbar
# ------------------------------------------------------------------
def on_scroll(event):
    if event.inaxes != ax:
        return
    base_scale = 1.2
    cur_xlim = ax.get_xlim()
    cur_ylim = ax.get_ylim()
    xdata, ydata = event.xdata, event.ydata
    scale_factor = 1 / base_scale if event.button == "up" else base_scale

    new_width = (cur_xlim[1] - cur_xlim[0]) * scale_factor
    new_height = (cur_ylim[1] - cur_ylim[0]) * scale_factor

    relx = (cur_xlim[1] - xdata) / (cur_xlim[1] - cur_xlim[0])
    rely = (cur_ylim[1] - ydata) / (cur_ylim[1] - cur_ylim[0])

    ax.set_xlim([xdata - new_width * (1 - relx), xdata + new_width * relx])
    ax.set_ylim([ydata - new_height * (1 - rely), ydata + new_height * rely])
    fig.canvas.draw_idle()


fig.canvas.mpl_connect("scroll_event", on_scroll)

plt.show()