import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import RESULTS_ROOT
from common.style import use_mnras_style
from angular_clustering import WavesWideClustering

use_mnras_style()


if __name__ == '__main__':
    ww = WavesWideClustering(
        n_photom_filepath  = '/mnt/lustre/projects/astro/general/sp624/waves-catas/d1m3p1f1/WAVES-N_d1m3p1f1.parquet',
        s_photom_filepath  = '/mnt/lustre/projects/astro/general/sp624/waves-catas/d1m3p1f1/WAVES-S_d1m3p1f1.parquet',
        n_stargal_filepath = '/research/astrodata/4most/WAVES/target_catalogues/star_gal_sep/WAVES-N_d1m3p1f1_Z22_stargal.parquet',
        s_stargal_filepath = '/research/astrodata/4most/WAVES/target_catalogues/star_gal_sep/WAVES-S_d1m3p1f1_Z22_stargal.parquet',
        n_randoms_filepath = '/mnt/lustre/projects/astro/general/sp624/waves_randoms/waves-wide_n_randoms.parquet',
        s_randoms_filepath = '/mnt/lustre/projects/astro/general/sp624/waves_randoms/waves-wide_s_randoms.parquet',
        results_directory  = '/mnt/lustre/projects/astro/general/sp624/angular_clustering_waves/202620307_magslices_total_mask++_final_yesmask_det16/',
        additional_masking=True, 
        mask_rectangles_filepath=str(RESULTS_ROOT / 'detector_16' / 'viking_det16_masks.json'),
    )

    all_results = ww.get_clustering_for_all_selections_to_run()
    