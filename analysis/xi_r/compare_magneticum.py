"""Magneticum vs WAVES: is the mock a good forward model of the WAVES
angular clustering?

Two comparisons, both treating WAVES as the data and Magneticum as the model.

1. w(theta), slice by slice
   WAVES w(theta) (WWN + WWS combined with inverse-variance weights, exactly
   as in limber_scaling_tests.py) against the Magneticum w(theta) in the same
   magnitude slice. Magneticum is interpolated (log w vs log theta) onto the
   WAVES bins. Residual strips show
       Delta log10 w = log10 w_WAVES - log10 w_Magneticum
   with the WAVES errors on the points and the Magneticum jackknife error as
   the band. chi^2 per slice uses sigma^2 = sigma_WAVES^2 + sigma_Mag^2
   (diagonal, linear w).

2. xi(r)
   Measured real-space Magneticum xi(r) against the xi(r) that
   limber_scaling_tests.py infers from the WAVES reference slice (by default
   18.5 < Z < 19.5). The WAVES xi(r) is fitted at z_ref and is carried to each
   Magneticum sample's z_eff with the best-fit clustering evolution, s =
   (1+z)/(1+z_ref):
       eps (default): xi(r, z) = s^-(3+eps) xi(r/s, z_ref)  (proper coords)
       eta          : xi(r, z) = s^-eta     xi(r,   z_ref)  (comoving coords)
   The band is the WAVES fit uncertainty (LF n(z) draws + fit errors), with
   the evolution-parameter error added in quadrature. Grey shading marks r
   outside the range that the WAVES reference slice constrains (central 68%
   of Limber weight, carried to z_eff).

Inputs
    WAVES w(theta) JSONs     $WAVES_AC_RUN or $WAVES_DATA/waves_ac/<RUN_NAME>
    WAVES xi(r) inference    plots/angular_clustering/maddox_results.pkl
                             (run limber_scaling_tests.py first)
    Magneticum xi(r)         $WAVES_DATA/magnet_xi_r/xi_r_*.npz
    Magneticum w(theta)      $WAVES_DATA/magnet_w_theta/w_theta_*.npz

Outputs (plots/xi_r/magneticum/)
    w_waves_vs_magneticum.pdf, xi_waves_vs_magneticum.pdf,
    waves_vs_magneticum.tex

Caveats: Magneticum slices cut on apparent m_z, WAVES on total Z; the two
surveys have different areas, so different integral constraints, which
matters most at theta >~ 1 deg.

Units: r in Mpc/h, theta in deg.
"""
import os
import re
import glob
import json
import math
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# shared project setup (analysis/common): paths + plot style
import sys
from pathlib import Path
_ANALYSIS = Path(globals().get('__file__', Path.cwd() / '_')).resolve().parents[1]
sys.path.insert(0, str(_ANALYSIS))
sys.path.insert(0, str(_ANALYSIS / 'angular_clustering'))
from common.paths import DATA_DIR, PLOTS_ROOT, topic_paths  # noqa: E402
from common.style import (COL_W, PAGE_W, use_mnras_style,  # noqa: E402
                          mag_label, slice_colours, no_grid)
from limber_scaling_tests import (RUN_NAME,  # noqa: E402
                                  combine_region_results, result_w_var,
                                  evolution_summary)

WAVES_RUN = os.environ.get('WAVES_AC_RUN', str(DATA_DIR / 'waves_ac' / RUN_NAME))
WAVES_PKL = str(PLOTS_ROOT / 'angular_clustering' / 'maddox_results.pkl')
XI_DIR = str(DATA_DIR / 'magnet_xi_r')
W_DIR = str(DATA_DIR / 'magnet_w_theta')
PLOT_DIR = str(topic_paths('xi_r')[0] / 'magneticum')

LN10 = math.log(10.0)
MS = 2.5
EB = dict(mec='white', mew=0.4, elinewidth=0.8, capsize=0)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
_EDGE_RE = re.compile(r'([\d.]+)\s*<\s*Z\s*<\s*([\d.]+)')


def _edges(label):
    m = _EDGE_RE.search(label)
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def _mag_key(lo, hi):
    """Hashable slice key, robust to '17.5' vs '17.50'."""
    return (round(lo, 2) if np.isfinite(lo) else None,
            round(hi, 2) if np.isfinite(hi) else None)


def _label(lo, hi):
    if np.isfinite(lo) and np.isfinite(hi):
        return f'{lo:g}<Z<{hi:g}'
    return f'Z<{hi:g}' if np.isfinite(hi) else f'Z>{lo:g}'


def load_waves_w(run_dir, regions=('WWN', 'WWS')):
    """Combined WAVES w(theta) per slice: {key: dict(label, theta, w, err)}."""
    res = []
    for f in sorted(glob.glob(os.path.join(run_dir, '*.json'))):
        with open(f) as fh:
            res.append(json.load(fh))
    if not res:
        raise FileNotFoundError(f'no WAVES w(theta) JSONs in {run_dir}')
    out = {}
    for c in combine_region_results(res, regions=regions, verbose=False):
        lab = c['selection']['survey_depth']
        th, w, var = result_w_var(c)
        lo, hi = _edges(lab)
        out[_mag_key(lo, hi)] = dict(label=_label(lo, hi), lo=lo, hi=hi,
                                     theta=th, w=w, err=np.sqrt(var))
    return out


def _load_npz(path, xkey, ykey):
    d = np.load(path)
    lo, hi = float(d['mag_min']), float(d['mag_max'])
    return dict(label=_label(lo, hi), lo=lo, hi=hi,
                x=np.asarray(d[xkey], float), y=np.asarray(d[ykey], float),
                err=np.asarray(d['err'], float), n=int(d['n_data']),
                z_eff=float(d['z_eff']) if 'z_eff' in d.files else np.nan)


def load_mag_w(w_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(w_dir, 'w_theta_*.npz'))):
        s = _load_npz(f, 'theta_centers', 'w')
        out[_mag_key(s['lo'], s['hi'])] = s
    return out


def load_mag_xi(xi_dir):
    out = [_load_npz(f, 'r_centers', 'xi')
           for f in sorted(glob.glob(os.path.join(xi_dir, 'xi_r_*.npz')))]
    # bright-to-faint, open-ended (Z < m) last
    return sorted(out, key=lambda s: (not np.isfinite(s['lo']),
                                      s['lo'] if np.isfinite(s['lo']) else 0))


def load_waves_xi(pkl):
    """WAVES xi(r) inference + evolution fit from the limber pickle."""
    with open(pkl, 'rb') as fh:
        res = pickle.load(fh)
    xk = next(k for k, v in res.items()
              if isinstance(v, dict) and v.get('kind') == 'xi_fit')
    ek = next((k for k, v in res.items()
               if isinstance(v, dict)
               and v.get('kind') in ('evolution', 'eta')), None)
    xf = res[xk]
    out = dict(ref=xf['ref_bin'], region=xf['region'], r=xf['r'],
               xi=xf['xi'], q16=xf['xi_q']['q16'], q84=xf['xi_q']['q84'],
               r_range=tuple(xf['r_range']), r_break=float(xf['r_break']),
               fit=xf['fit'], model='eta', value=0.0, value_err=0.0,
               z_ref=0.0,
               evolution=xf.get('evolution', ''))
    if ek is not None:
        e = res[ek]
        model, v, lo, hi, _ = evolution_summary(e)
        errs = [x for x in (lo, hi) if x is not None]
        out.update(model=model, value=v, z_ref=e['z_ref'],
                   value_err=float(np.mean(errs)) if errs else np.nan)
    return out


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------
def _interp_logw(th_new, th, w, err):
    """Magneticum w and err at th_new, interpolating log w in log theta over
    the positive bins; NaN outside the Magneticum range."""
    ok = (w > 0) & np.isfinite(err)
    lt = np.log(th[ok])
    wi = np.exp(np.interp(np.log(th_new), lt, np.log(w[ok]),
                          left=np.nan, right=np.nan))
    ei = np.exp(np.interp(np.log(th_new), lt, np.log(err[ok] / w[ok]),
                          left=np.nan, right=np.nan)) * wi
    return wi, ei


def compare_w(waves, mag, thmin=None, thmax=None):
    rows = []
    for key in sorted(set(waves) & set(mag), key=lambda k: k[0] or 0):
        W, M = waves[key], mag[key]
        th = W['theta']
        wm, em = _interp_logw(th, M['x'], M['y'], M['err'])
        use = np.isfinite(W['w']) & np.isfinite(wm)
        if thmin is not None:
            use &= th >= thmin
        if thmax is not None:
            use &= th <= thmax
        s2 = W['err'] ** 2 + em ** 2
        chi2 = float(np.sum((W['w'] - wm)[use] ** 2 / s2[use]))
        pos = use & (W['w'] > 0) & (wm > 0)
        dlog = np.log10(W['w'][pos] / wm[pos])
        sl = W['err'][pos] / (W['w'][pos] * LN10)
        mean = (float(np.sum(dlog / sl ** 2) / np.sum(sl ** -2))
                if pos.any() else np.nan)
        mean_err = float(np.sum(sl ** -2) ** -0.5) if pos.any() else np.nan
        rows.append(dict(label=W['label'], W=W, M=M, w_mag_i=wm, err_mag_i=em,
                         use=use, chi2=chi2, n=int(use.sum()),
                         dlog_mean=mean, dlog_mean_err=mean_err))
    return rows


def r_range_at(wx, z):
    """Comoving r range the WAVES reference constrains, carried to z (it
    moves with (1+z) under eps, where the shape is fixed in proper coords)."""
    sz = (1 + z) / (1 + wx['z_ref']) if wx['model'] == 'eps' else 1.0
    return wx['r_range'][0] * sz, wx['r_range'][1] * sz


def waves_xi_at(wx, r, z):
    """WAVES xi(r) carried to redshift z: (central, lo, hi) on grid r."""
    sz = (1 + z) / (1 + wx['z_ref'])
    if wx['model'] == 'eps':
        F, rr = sz ** -(3 + wx['value']), np.asarray(r, float) / sz
    else:
        F, rr = sz ** -wx['value'], np.asarray(r, float)
    lr, lrr = np.log(wx['r']), np.log(rr)
    c = np.exp(np.interp(lrr, lr, np.log(wx['xi']))) * F
    lo = np.exp(np.interp(lrr, lr, np.log(wx['q16']))) * F
    hi = np.exp(np.interp(lrr, lr, np.log(wx['q84']))) * F
    # evolution-parameter error, in quadrature in log space
    s_eta = abs(math.log10(sz)) * wx['value_err']
    s_lo = np.hypot(np.log10(c / lo), s_eta)
    s_hi = np.hypot(np.log10(hi / c), s_eta)
    return c, c * 10 ** -s_lo, c * 10 ** s_hi


def compare_xi(wx, mag_xi, rmin=None, rmax=None):
    rows = []
    for s in mag_xi:
        z = s['z_eff'] if np.isfinite(s['z_eff']) else wx['z_ref']
        r_lo, r_hi = r_range_at(wx, z)
        c, lo, hi = waves_xi_at(wx, s['x'], z)
        use = (s['y'] > 0) & (s['x'] >= max(r_lo, rmin or 0)) & \
              (s['x'] <= min(r_hi, rmax or np.inf))
        sig_m = s['err'] / (s['y'] * LN10)
        sig_w = 0.5 * np.log10(hi / lo)
        with np.errstate(invalid='ignore', divide='ignore'):
            d = np.log10(s['y'] / c)
        s2 = sig_m ** 2 + sig_w ** 2
        chi2 = float(np.sum(d[use] ** 2 / s2[use]))
        mean = float(np.sum(d[use] / s2[use]) / np.sum(1 / s2[use])) \
            if use.any() else np.nan
        mean_err = float(np.sum(1 / s2[use]) ** -0.5) if use.any() else np.nan
        rows.append(dict(label=s['label'], s=s, z=z, use=use, chi2=chi2,
                         n=int(use.sum()), dlog_mean=mean,
                         dlog_mean_err=mean_err))
    return rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _strip_ylim(*arrays, floor=0.2, cap=1.0):
    v = np.concatenate([np.abs(np.ravel(a)) for a in arrays if np.size(a)]
                       or [np.zeros(1)])
    v = v[np.isfinite(v)]
    m = min(max(1.2 * v.max() if v.size else floor, floor), cap)
    return -m, m


def draw_w(rows, colours, width=COL_W, main_h=2.3, strip_h=0.6, alpha=0.3,
           mock='Magneticum'):
    """Top: WAVES points, Magneticum line + jackknife band.
    Strips: log10(w_WAVES / w_Mag); band = Magneticum error."""
    n = len(rows)
    fig = plt.figure(figsize=(width, main_h + strip_h * n))
    gs = fig.add_gridspec(1 + n, 1, height_ratios=[main_h] + [strip_h] * n,
                          hspace=0)
    ax0 = fig.add_subplot(gs[0])
    raxes = [fig.add_subplot(gs[i + 1], sharex=ax0) for i in range(n)]
    res_all = []
    for row, ar in zip(rows, raxes):
        c = colours[row['label']]
        W, M = row['W'], row['M']
        mp = M['y'] > 0
        ax0.fill_between(M['x'][mp], np.clip(M['y'] - M['err'], M['y'] * 1e-2,
                                             None)[mp],
                         (M['y'] + M['err'])[mp], color=c, alpha=alpha, lw=0)
        ax0.plot(M['x'][mp], M['y'][mp], color=c, lw=0.9, zorder=2)
        wp = W['w'] > 0
        ax0.errorbar(W['theta'][wp], W['w'][wp], yerr=W['err'][wp], fmt='o',
                     ms=MS, color=c, zorder=3, label=mag_label(row['label']),
                     **EB)

        wm, em = row['w_mag_i'], row['err_mag_i']
        pos = wp & (wm > 0)
        d = np.log10(W['w'][pos] / wm[pos])
        res_all.append(d[row['use'][pos]])
        ar.errorbar(W['theta'][pos], d,
                    yerr=W['err'][pos] / (W['w'][pos] * LN10),
                    fmt='o', ms=MS, color=c, zorder=3, **EB)
        band = np.where(wm > 0, em / (np.abs(wm) * LN10), np.nan)
        ok = np.isfinite(band)
        ar.fill_between(W['theta'][ok], -band[ok], band[ok], color=c,
                        alpha=alpha, lw=0)
        ar.axhline(0, color='k', ls=':', lw=0.8)
        ar.text(0.98, 0.9, mag_label(row['label']), transform=ar.transAxes,
                ha='right', va='top', fontsize='small')
        ar.yaxis.set_major_locator(MaxNLocator(3, prune='both'))
    lim = _strip_ylim(*res_all, floor=0.3, cap=1.0)
    for ar in raxes:
        ar.set_ylim(lim)
    for a in [ax0] + raxes[:-1]:
        a.tick_params(labelbottom=False)
    ax0.set(xscale='log', yscale='log', ylabel=r'$w(\theta)$')
    raxes[-1].set(xlabel=r'$\theta$ [deg]')
    raxes[n // 2].set_ylabel(r'$\Delta\log_{10} w$')
    h = [plt.Line2D([], [], color='0.3', marker='o', ls='', ms=MS),
         plt.Line2D([], [], color='0.3', lw=0.9)]
    leg = ax0.legend(loc='lower left', ncol=2, fontsize='x-small')
    ax0.add_artist(leg)
    ax0.legend(h, ['WAVES', mock], loc='upper right',
               fontsize='x-small')
    fig.align_ylabels([ax0] + raxes)
    no_grid(ax0, *raxes)
    return fig


def draw_xi(rows, wx, colours, width=PAGE_W, main_h=2.2, strip_h=0.9,
            alpha=0.3, mock='Magneticum'):
    """One column per Magneticum sample: measured xi(r) (points) against the
    WAVES-inferred xi(r) at that sample's z_eff (line + band)."""
    n = len(rows)
    fig = plt.figure(figsize=(width, main_h + strip_h))
    gs = fig.add_gridspec(2, n, height_ratios=[main_h, strip_h],
                          hspace=0, wspace=0)
    axes = []
    for j, row in enumerate(rows):
        s = row['s']
        c = colours.get(row['label'], 'C0')
        ax = fig.add_subplot(gs[0, j], sharey=axes[0][0] if axes else None)
        ar = fig.add_subplot(gs[1, j], sharex=ax,
                             sharey=axes[0][1] if axes else None)
        axes.append((ax, ar))
        rg = np.geomspace(s['x'].min() / 1.3, s['x'].max() * 1.3, 200)
        r_lo, r_hi = r_range_at(wx, row['z'])
        cw, lo, hi = waves_xi_at(wx, rg, row['z'])
        ax.fill_between(rg, lo, hi, color='0.5', alpha=alpha, lw=0)
        ax.plot(rg, cw, color='k', lw=0.9, zorder=2)
        pos = s['y'] > 0
        ax.errorbar(s['x'][pos], s['y'][pos], yerr=s['err'][pos], fmt='o',
                    ms=MS, color=c, zorder=3, **EB)
        cm, lom, him = waves_xi_at(wx, s['x'], row['z'])
        d = np.log10(s['y'][pos] / cm[pos])
        ar.errorbar(s['x'][pos], d, yerr=s['err'][pos] / (s['y'][pos] * LN10),
                    fmt='o', ms=MS, color=c, zorder=3, **EB)
        ar.fill_between(rg, np.log10(lo / cw), np.log10(hi / cw), color='0.5',
                        alpha=alpha, lw=0)
        ar.axhline(0, color='k', ls=':', lw=0.8)
        for a in (ax, ar):
            a.axvspan(rg.min(), r_lo, color='0.92', lw=0, zorder=0)
            a.axvspan(r_hi, rg.max(), color='0.92', lw=0, zorder=0)
            a.axvline(wx['r_break'], color='0.5', ls=':', lw=0.7)
            a.set_xlim(rg.min(), rg.max())
        ax.text(0.95, 0.95, mag_label(row['label']) + '\n'
                + rf'$z_{{\rm eff}} = {row["z"]:.2f}$',
                transform=ax.transAxes, ha='right', va='top',
                fontsize='small')
        ax.set(xscale='log', yscale='log')
        ar.set(xscale='log', xlabel=r'$r$ [$h^{-1}$ Mpc]', ylim=(-0.8, 0.8))
        ar.yaxis.set_major_locator(MaxNLocator(3, prune='both'))
        ax.tick_params(labelbottom=False)
        if j:
            ax.tick_params(labelleft=False)
            ar.tick_params(labelleft=False)
        no_grid(ax, ar)
    axes[0][0].set_ylabel(r'$\xi(r)$')
    axes[0][1].set_ylabel(r'$\Delta\log_{10}\xi$')
    h = [plt.Line2D([], [], color='0.3', marker='o', ls='', ms=MS),
         plt.Line2D([], [], color='k', lw=0.9)]
    axes[0][0].legend(h, [mock, f'WAVES ({mag_label(wx["ref"])})'],
                      loc='lower left', fontsize='x-small')
    fig.align_ylabels([axes[0][0], axes[0][1]])
    return fig


def write_table(w_rows, xi_rows, wx, path, mock='Magneticum'):
    L = [r'\begin{table}', r'\centering',
         rf'\caption{{{mock} against WAVES. $\langle\Delta\log_{{10}}\rangle$ '
         rf'is the inverse-variance mean of $\log_{{10}}$(WAVES/{mock}) for '
         rf'$w(\theta)$ and $\log_{{10}}$({mock}/WAVES) for $\xi(r)$; '
         r'$\chi^2$ uses diagonal errors from both.}',
         rf'\label{{tab:waves_{mock.lower()}}}', r'\begin{tabular}{lcccc}', r'\hline',
         r'Slice & Statistic & $\langle\Delta\log_{10}\rangle$ & $\chi^2$ '
         r'& $N$ \\', r'\hline']
    for r in w_rows:
        L.append(rf'{mag_label(r["label"])} & $w(\theta)$ & '
                 rf'${r["dlog_mean"]:+.3f} \pm {r["dlog_mean_err"]:.3f}$ & '
                 rf'{r["chi2"]:.1f} & {r["n"]} \\')
    L.append(r'\hline')
    for r in xi_rows:
        L.append(rf'{mag_label(r["label"])} & $\xi(r)$ & '
                 rf'${r["dlog_mean"]:+.3f} \pm {r["dlog_mean_err"]:.3f}$ & '
                 rf'{r["chi2"]:.1f} & {r["n"]} \\')
    L += [r'\hline', r'\end{tabular}', r'\end{table}']
    with open(path, 'w') as fh:
        fh.write('\n'.join(L) + '\n')


# ---------------------------------------------------------------------------
def main(argv=None, mock='Magneticum', xi_dir=XI_DIR, w_dir=W_DIR,
         plot_dir=PLOT_DIR, description=None):
    """Shared driver: compare_cosmodc2.py calls it with the CosmoDC2 name and
    folders. Output files are named w_waves_vs_<mock>.pdf etc."""
    stem = mock.lower()
    ap = argparse.ArgumentParser(description=description
                                 or __doc__.split('\n')[0])
    ap.add_argument('--waves-run', default=WAVES_RUN,
                    help='folder of WAVES w(theta) JSONs')
    ap.add_argument('--waves-pkl', default=WAVES_PKL,
                    help='limber_scaling_tests products (maddox_results.pkl)')
    ap.add_argument('--xi-dir', default=xi_dir)
    ap.add_argument('--w-dir', default=w_dir)
    ap.add_argument('--plot-dir', default=plot_dir)
    ap.add_argument('--thmin', type=float, default=None,
                    help='theta range for the w chi^2 [deg]')
    ap.add_argument('--thmax', type=float, default=None)
    ap.add_argument('--rmin', type=float, default=None,
                    help='extra r cut for the xi chi^2 (always within the '
                         'WAVES-constrained range)')
    ap.add_argument('--rmax', type=float, default=None)
    ap.add_argument('--no-tex', action='store_true')
    a = ap.parse_args(argv)

    use_mnras_style(use_tex=not a.no_tex)
    os.makedirs(a.plot_dir, exist_ok=True)

    waves_w = load_waves_w(a.waves_run)
    mag_w = load_mag_w(a.w_dir)
    w_rows = compare_w(waves_w, mag_w, a.thmin, a.thmax)
    wx = load_waves_xi(a.waves_pkl)
    xi_rows = compare_xi(wx, load_mag_xi(a.xi_dir), a.rmin, a.rmax)

    colours = slice_colours([r['label'] for r in w_rows]
                            + [r['label'] for r in xi_rows])

    print(f'w(theta): WAVES {wx["region"]} vs {mock} '
          f'[<log10 WAVES/{mock}>, chi2 / N]')
    for r in w_rows:
        print(f'  {r["label"]:>13}: {r["dlog_mean"]:+.3f} +- '
              f'{r["dlog_mean_err"]:.3f}, chi2 = {r["chi2"]:.1f} / {r["n"]}')
    print(f'xi(r): {mock} vs WAVES {wx["ref"]} inference, '
          f'{wx["model"]} = {wx["value"]:.2f} +- {wx["value_err"]:.2f}, '
          f'z_ref = {wx["z_ref"]:.3f}, r in '
          f'{wx["r_range"][0]:.2f}-{wx["r_range"][1]:.1f} Mpc/h '
          f'[<log10 {mock}/WAVES>, chi2 / N]')
    for r in xi_rows:
        print(f'  {r["label"]:>13} (z_eff {r["z"]:.3f}): '
              f'{r["dlog_mean"]:+.3f} +- {r["dlog_mean_err"]:.3f}, '
              f'chi2 = {r["chi2"]:.1f} / {r["n"]}')

    names = [f'w_waves_vs_{stem}.pdf', f'xi_waves_vs_{stem}.pdf',
             f'waves_vs_{stem}.tex']
    fig = draw_w(w_rows, colours, mock=mock)
    fig.savefig(os.path.join(a.plot_dir, names[0]))
    fig = draw_xi(xi_rows, wx, colours, mock=mock)
    fig.savefig(os.path.join(a.plot_dir, names[1]))
    write_table(w_rows, xi_rows, wx, os.path.join(a.plot_dir, names[2]),
                mock=mock)
    plt.close('all')
    print(f'wrote {", ".join(names)} to {a.plot_dir}')


if __name__ == '__main__':
    main()
