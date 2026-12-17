# waves_angular_clustering

Angular clustering analysis for WAVES: w(θ) measurements, Limber/Maddox scaling
tests, n(z) and luminosity-function modelling, VIKING detector-16 masking, and
comparisons with the SHARKS and Magneticum mocks.

## Layout

```
analysis/                 code and notebooks, one folder per topic
  common/                 shared by every script: paths.py (repo paths) and
                          style.py (the MNRAS plot style, slice labels/colours)
  angular_clustering/     w(θ) pipeline (angular_clustering.py, run_waves_wide.py)
                          and the Limber/Maddox scaling tests
  detector_16/            VIKING chip-16 footprints and stacked-density checks
  stacked_masks/          star/ghost mask stacking
  kcorrection/            DEVILS-based Z-band k-correction
  luminosity_function/    DEVILS LF fits
  n_z/                    n(z) models and fits
  xi_r/                   3D ξ(r) and w(θ) for the mocks, WAVES vs Magneticum comparison
plots/<topic>/            figures written by the code (PNGs are git-ignored, PDFs tracked)
results/<topic>/          small derived products used downstream (mask JSON, fit tables)
data/                     git-ignored: catalogues, mock outputs, caches
```

## Paths

Each script works out the repo root itself and writes:

- figures to `plots/<topic>/`
- small outputs to `results/<topic>/`
- local data and caches to `$WAVES_DATA`, which defaults to `<repo>/data`

To keep the data somewhere else, symlink it (`ln -s /path/to/data data`) or set
`export WAVES_DATA=/path/to/data`.

Input catalogues are still set as absolute paths near the top of each script
(laptop: `~/Downloads/...`, cluster: `/mnt/lustre/...`).

Magneticum (needs `$WAVES_DATA/waves_ac/<run>` for the WAVES w(θ)):

```
python analysis/xi_r/magneticum_xi_r.py          # -> $WAVES_DATA/magnet_xi_r
python analysis/xi_r/w_theta_magneticum.py       # -> $WAVES_DATA/magnet_w_theta
python analysis/angular_clustering/limber_scaling_tests.py   # WAVES xi(r) inference
python analysis/xi_r/compare_magneticum.py       # WAVES vs Magneticum -> plots/xi_r/magneticum/
```

CosmoDC2 (run on the cluster; needs the extracted `cosmodc2_zlt22p5.parquet`,
path set in `analysis/xi_r/cosmodc2_common.py` or passed with `--input`, plus
`treecorr`). Both use the unlensed `ra_true`, `dec_true`,
`redshift_true` and `mag_true_z_lsst`, the same magnitude samples as
Magneticum, and cut to RA 50–73°, Dec −44 to −26° (randoms uniform in that
box):

```
python analysis/xi_r/cosmodc2_xi_r.py --nthreads 32      # -> $WAVES_DATA/cosmodc2_xi_r
python analysis/xi_r/w_theta_cosmodc2.py --nthreads 32   # -> $WAVES_DATA/cosmodc2_w_theta
python analysis/xi_r/compare_cosmodc2.py                 # WAVES vs CosmoDC2 -> plots/xi_r/cosmodc2/
```

`compare_cosmodc2.py` runs the same comparison as `compare_magneticum.py`
(it reuses its functions), reading the CosmoDC2 output folders instead.

n(z) check (runs locally in ~20 s): the LF n(z) used by
`limber_scaling_tests.py`, with its 1σ band, against the WAVES-N photo-z and
CosmoDC2 n(z) in the six w(θ) slices:

```
python analysis/n_z/nz_lf_photoz_cosmodc2.py     # -> plots/n_z/nz_lf_photoz_cosmodc2.pdf
```

`limber_scaling_tests.py` options:
- `--method repo` (default): Limber projection, double power-law ξ(r), and
  two-slope scaling at the fitted slopes.
- `--method maddox96`: follows the Maddox et al. (1996) scripts. It uses the
  exact (non-Limber) projection, a single power-law ξ(r), and scaling slopes
  fixed at γ = 1.7 and 4. Its output goes to
  `plots/angular_clustering/maddox96/`.
- `--evolution eps` (default) keeps the shape of ξ(r) fixed in proper
  coordinates. `--evolution eta` keeps it fixed in comoving coordinates.

Both methods share the luminosity-function n(z) and the corrected scaling
sign.

## Plot style

All figures use one style, defined in `analysis/common/style.py`: the
`limber_scaling_tests` MNRAS style, which is `style1` with MNRAS sizes on top.
Scripts call `use_mnras_style()` once. Size paper figures with `COL_W` (single
column) or `PAGE_W` (full page). The paper-figure modules pass `use_tex=True`
for real LaTeX. Everything else uses mathtext with Computer Modern, which looks
the same but doesn't break on labels containing `_` or `%`.
