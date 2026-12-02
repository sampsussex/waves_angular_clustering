"""Repo-relative locations used by every analysis script.

    plots/<topic>/     figures
    results/<topic>/   small derived products (tracked)
    $WAVES_DATA        data and caches; default <repo>/data (git-ignored)
"""
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get('WAVES_DATA', REPO_DIR / 'data'))
PLOTS_ROOT = REPO_DIR / 'plots'
RESULTS_ROOT = REPO_DIR / 'results'


def topic_paths(topic):
    """(PLOT_DIR, RESULTS_DIR, plot_path, results_path) for one topic.

    plot_path(name): bare file names go to PLOT_DIR (created on demand);
    names that already include a directory are returned unchanged.
    results_path(name): RESULTS_DIR / name (created on demand)."""
    plot_dir = PLOTS_ROOT / topic
    results_dir = RESULTS_ROOT / topic

    def plot_path(name):
        p = Path(name)
        if p.parent != Path('.'):
            return p
        plot_dir.mkdir(parents=True, exist_ok=True)
        return plot_dir / p

    def results_path(name):
        results_dir.mkdir(parents=True, exist_ok=True)
        return results_dir / name

    return plot_dir, results_dir, plot_path, results_path
