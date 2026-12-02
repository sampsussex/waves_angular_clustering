# waves_angular_clustering

Angular clustering analysis for WAVES: w(θ) measurements, Limber/Maddox scaling
tests, n(z) and luminosity-function modelling, VIKING detector-16 masking, and
comparisons with the SHARKS and Magneticum mocks.

## Layout

```
analysis/                 code and notebooks, one folder per topic
  angular_clustering/     w(θ) pipeline (angular_clustering.py, run_waves_wide.py)
                          and the Limber/Maddox scaling tests
  detector_16/            VIKING chip-16 footprints and stacked-density checks
  stacked_masks/          star/ghost mask stacking
  kcorrection/            DEVILS-based Z-band k-correction
  luminosity_function/    DEVILS LF fits
  n_z/                    n(z) models and fits
  xi_r/                   3D ξ(r) and w(θ) for the mocks, Magneticum Limber comparison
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

Magneticum example:

```
python analysis/xi_r/magneticum_xi_r.py          # -> $WAVES_DATA/magneticum/xi_output
python analysis/xi_r/w_theta_magneticum.py       # -> $WAVES_DATA/magneticum/wtheta_output
python analysis/xi_r/compare_magneticum.py --make-nz   # on the machine with the catalogue
python analysis/xi_r/compare_magneticum.py       # -> plots/xi_r/magneticum/
```
