"""CosmoDC2 vs WAVES: is the mock a good forward model of the WAVES angular
clustering?

The same two comparisons as compare_magneticum.py (whose functions this reuses),
with CosmoDC2 as the model:

1. w(theta), slice by slice: WAVES (WWN + WWS combined) against the CosmoDC2
   w(theta) in the same magnitude slice, with residual strips
   Delta log10 w = log10 w_WAVES - log10 w_CosmoDC2.
2. xi(r): measured real-space CosmoDC2 xi(r) against the xi(r) inferred from
   the WAVES reference slice by limber_scaling_tests.py, carried to each
   CosmoDC2 sample's z_eff with the best-fit clustering evolution.

Inputs
    WAVES w(theta) JSONs     $WAVES_AC_RUN or $WAVES_DATA/waves_ac/<RUN_NAME>
    WAVES xi(r) inference    plots/angular_clustering/maddox_results.pkl
                             (run limber_scaling_tests.py first)
    CosmoDC2 xi(r)           $WAVES_DATA/cosmodc2_xi_r/xi_r_*.npz
    CosmoDC2 w(theta)        $WAVES_DATA/cosmodc2_w_theta/w_theta_*.npz
                             (from cosmodc2_xi_r.py, w_theta_cosmodc2.py)

Outputs (plots/xi_r/cosmodc2/)
    w_waves_vs_cosmodc2.pdf, xi_waves_vs_cosmodc2.pdf, waves_vs_cosmodc2.tex

Caveats: CosmoDC2 slices cut on the unlensed apparent mag_true_z_lsst (LSST z),
WAVES on total VISTA Z; CosmoDC2 covers ~340 deg^2 after the box cut, so the
integral constraint differs from WAVES at theta >~ 1 deg. The cosmologies
differ slightly (Outer Rim WMAP-7 vs the WAVES analysis), which shifts r in
Mpc/h by a few per cent at most.

Same options as compare_magneticum.py (--xi-dir, --w-dir, --plot-dir, --thmin,
--thmax, --rmin, --rmax, --no-tex, ...).
"""
import sys
from pathlib import Path

_HERE = Path(globals().get('__file__', Path.cwd() / '_')).resolve().parent
sys.path.insert(0, str(_HERE))
import compare_magneticum as cm  # noqa: E402

XI_DIR = str(cm.DATA_DIR / 'cosmodc2_xi_r')
W_DIR = str(cm.DATA_DIR / 'cosmodc2_w_theta')
PLOT_DIR = str(cm.topic_paths('xi_r')[0] / 'cosmodc2')

if __name__ == '__main__':
    cm.main(mock='CosmoDC2', xi_dir=XI_DIR, w_dir=W_DIR, plot_dir=PLOT_DIR,
            description=__doc__.split('\n')[0])
