
"""MNRAS-formatted figures and LaTeX tables for the Maddox scaling analysis.

Needs only numpy and matplotlib, so saved results can be re-drawn without
refitting:

    python maddox_figures.py maddox_results.pkl [plot_dir] [--tag WWC] [--no-tex]

or, from Python,

    import maddox_figures as mf
    res = mf.load_results('maddox_results.pkl')
    mf.make_all(res, plot_dir, tag='WWC')

AngularClusteringPlots (maddox_scaling.py) calls the same draw_* functions,
so figures made during the fit and figures re-drawn later look identical.

Layout
  * style1 is the base style; MNRAS-scale overrides are layered on top
    (16pt fonts / 3pt lines are far too big at a 3.3in column width)
  * figures sized to MNRAS widths: single column 240pt, full page 504pt
  * no titles; legends show only the magnitude slice
  * Maddox residual strips:
      - points carry only their statistical errors (resid_err)
      - the n(z) uncertainty is a 1-sigma band,
        sigma_nz = sqrt(resid_err_tot^2 - resid_err^2), centred on the
        predicted offset (nz_band_centre='model') or on zero ('zero')
      - the dashed line is the predicted offset; its fit band is not drawn
"""
import os
import re
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# ---------------------------------------------------------------------------
# Style: shared with every script, see analysis/common/style.py
# ---------------------------------------------------------------------------
# shared project setup (analysis/common): paths + plot style
import sys
from pathlib import Path
sys.path.insert(0, str(Path(globals().get('__file__', Path.cwd() / '_'))
                       .resolve().parents[1]))
from common.style import (style1, mnras, COL_W, PAGE_W,  # noqa: E402,F401
                          use_mnras_style as _use_style, mag_label,
                          sort_labels, slice_colours, relabel_legend,
                          no_grid as _no_grid)


def use_mnras_style(use_tex=True):
    """Shared style; LaTeX on by default for the paper figures."""
    return _use_style(use_tex)


def percentiles(X, axis=0):
    """2.5/16/50/84/97.5 percentiles of the rows of X."""
    X = np.asarray(X, float)
    q = np.percentile(X, [2.5, 16, 50, 84, 97.5], axis=axis)
    return dict(q025=q[0], q16=q[1], q50=q[2], q84=q[3], q975=q[4])


def draw_band(ax, x, q, colour, sigma=1, alpha=0.3, edges=False, **kw):
    """Fill the 1 sigma (16-84%) or 2 sigma (2.5-97.5%) band of percentiles q."""
    lo, hi = ((q['q16'], q['q84']) if sigma == 1 else (q['q025'], q['q975']))
    ax.fill_between(x, lo, hi, color=colour, alpha=alpha, lw=0, **kw)
    if edges:
        ax.plot(x, lo, color=colour, lw=0.5)
        ax.plot(x, hi, color=colour, lw=0.5)


def save_results(path, products):
    with open(path, 'wb') as fh:
        pickle.dump(products, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_results(path):
    with open(path, 'rb') as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def draw_nz(d, colours, sigma=1, xlim=(0, 1.5), lw=1.2, show_median=False,
            width=COL_W, height=2.4, legend_kw=None):
    """LF n(z) per slice with the 1-sigma LF-error band."""
    fig, ax = plt.subplots(figsize=(width, height))
    for s in d['slices']:
        c = colours.get(s['label'], 'k')
        if s.get('q') is not None:
            draw_band(ax, d['z'], s['q'], c, sigma, alpha=0.3)
        ax.plot(d['z'], s['p'], color=c, lw=lw, label=s['label'])
        if show_median:
            ax.axvline(s['zmed'], color=c, ls=':', lw=0.6)
    ax.set(xlabel=r'$z$', ylabel=r'$p(z)$', xlim=xlim)
    ax.set_ylim(bottom=0)
    _no_grid(ax)
    relabel_legend(ax, **{'loc': 'upper right', **(legend_kw or {})})
    return fig, ax


def draw_xi_fit(d, colour='C0', sigma=1, width=PAGE_W, height=2.6,
                shade_unconstrained=True):
    """Left: inferred xi(r) with band. Right: reference w(theta) + Limber fit."""
    fig, (ax_xi, ax_w) = plt.subplots(1, 2, figsize=(width, height))
    r = np.asarray(d['r'])
    draw_band(ax_xi, r, d['xi_q'], colour, sigma, alpha=0.3)
    ax_xi.plot(r, d['xi'], color=colour)
    if d.get('fit', {}).get('xi_model') != 'power_law':
        ax_xi.axvline(d['r_break'], color='grey', ls=':', lw=0.8)
    if shade_unconstrained:
        r_lo, r_hi = d['r_range']
        ax_xi.axvspan(r.min(), r_lo, color='0.92', lw=0, zorder=0)
        ax_xi.axvspan(r_hi, r.max(), color='0.92', lw=0, zorder=0)
    ax_xi.set(xscale='log', yscale='log', xlim=(r.min(), r.max()),
              xlabel=r'$r$ [$h^{-1}$ Mpc]', ylabel=r'$\xi(r)$')

    th, w, sig = map(np.asarray, (d['theta'], d['w'], d['sig']))
    pos = w > 0
    draw_band(ax_w, d['theta_grid'], d['w_q'], colour, sigma, alpha=0.3)
    ax_w.plot(d['theta_grid'], d['w_model'], color=colour)
    ax_w.errorbar(th[pos], w[pos], yerr=sig[pos], fmt='o', color='k',
                  ms=3, elinewidth=0.8, zorder=3)
    ax_w.set(xscale='log', yscale='log', xlabel=r'$\theta$ [deg]',
             ylabel=r'$w(\theta)$')
    ax_w.legend([Line2D([], [], color='k', marker='o', ls='none', ms=3)],
                [mag_label(d['ref_bin'])], loc='upper right')
    _no_grid(ax_xi, ax_w)
    fig.tight_layout()
    return fig, (ax_xi, ax_w)


def draw_maddox(d, colours, sigma=1, include=None, xlim=(3e-3, 10),
                ylim=None, resid_ylim=(-0.3, 0.3), nz_band_centre='model',
                show_model=True, show_break=False, width=COL_W, main_h=2.3,
                strip_h=0.65, ms=2.5, legend_kw=None,
                xlabel=r"$\theta' = (D/D_{\rm ref})\,\theta$ [deg]",
                ylabel=r"$w'$"):
    """Scaled w'(theta') + one residual strip per non-reference slice.

    Main panel: reference model and band in black; each slice's points with
    statistical errors, plus a light cross for the scaling uncertainty
    (theta and w shifts from the LF draws).
    Residual strips:
      points : resid with statistical errors only (resid_err)
      band   : 1-sigma n(z) uncertainty, sqrt(resid_err_tot^2 - resid_err^2),
               centred on the predicted offset ('model') or on zero ('zero')
      dashed : predicted offset (offset_model)
    """
    sl = [s for s in d['slices'] if include is None or s['label'] in include]
    strips = [s for s in sl if not s['is_ref']]
    n = len(strips)

    fig = plt.figure(figsize=(width, main_h + strip_h * n))
    gs = fig.add_gridspec(1 + n, 1, height_ratios=[main_h] + [strip_h] * n,
                          hspace=0)
    ax0 = fig.add_subplot(gs[0])
    raxes = [fig.add_subplot(gs[i + 1], sharex=ax0) for i in range(n)]

    # -- main panel
    for s in sl:
        c = colours.get(s['label'], 'k')
        ts, ws, es = (np.asarray(s[k], float) for k in
                      ('theta_scaled', 'w_scaled', 'w_scaled_err'))
        if s['is_ref']:
            draw_band(ax0, s['theta_grid_scaled'], s['w_q'], 'k', sigma,
                      alpha=0.15)
            ax0.plot(s['theta_grid_scaled'], s['w_model'], 'k-', lw=1.0,
                     zorder=2)
        fx = s['D_ratio_err'] / s['D_ratio']
        fy = s['w_ratio_err'] / s['w_ratio']
        if fx > 0 or fy > 0:
            ax0.errorbar(ts, ws, xerr=ts * fx, yerr=np.hypot(es, ws * fy),
                         fmt='none', ecolor=c, elinewidth=0.6, alpha=0.35,
                         zorder=2)
        ax0.errorbar(ts, ws, yerr=es, fmt='o', ms=ms, color=c, mec='white',
                     mew=0.4, elinewidth=0.8, zorder=3,
                     label=mag_label(s['label']))
    ax0.set(xscale='log', yscale='log', ylabel=ylabel)
    if ylim:
        ax0.set_ylim(*ylim)
    lk = dict(loc='lower left', ncol=2 if len(sl) > 4 else 1, markerscale=1.5)
    lk.update(legend_kw or {})
    ax0.legend(**lk)

    # -- residual strips
    for ax, s in zip(raxes, strips):
        c = colours.get(s['label'], 'k')
        st = s.get('strip')
        ax.axhline(0, color='k', lw=0.8, ls=':', zorder=1)
        if st is None:
            ax.text(0.5, 0.5, 'no overlap with reference',
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=6, alpha=0.6)
        else:
            x = np.asarray(st['theta_scaled'], float)
            r = np.asarray(st['resid'], float)
            stat = np.asarray(st['resid_err'], float)
            tot = np.asarray(st['resid_err_tot'], float)
            sig_nz = np.sqrt(np.clip(tot ** 2 - stat ** 2, 0, None))
            g = np.asarray(st['offset_grid'], float)
            o = np.argsort(x)
            sig_g = np.interp(np.log(g), np.log(x[o]), sig_nz[o])
            centre = (np.asarray(st['offset_model'], float)
                      if nz_band_centre == 'model' else np.zeros_like(g))
            ax.fill_between(g, centre - sig_g, centre + sig_g, color=c,
                            alpha=0.3, lw=0, zorder=0)
            if show_model:
                ax.plot(g, st['offset_model'], 'k--', lw=0.8, zorder=2)
            ax.errorbar(x, r, yerr=stat, fmt='o', ms=ms, color=c,
                        mec='white', mew=0.4, elinewidth=0.8, zorder=3)
        ax.set_ylim(*resid_ylim)
        ax.yaxis.set_major_locator(MaxNLocator(3, prune='both'))
        ax.text(0.985, 0.92, mag_label(s['label']), transform=ax.transAxes,
                fontsize=6.5, ha='right', va='top',
                bbox=dict(fc='white', ec='none', alpha=0.7, pad=0.5))

    if show_break:
        for a in [ax0] + raxes:
            a.axvline(d['theta_break_deg'], color='grey', ls=':', lw=0.6)
    for a in [ax0] + raxes[:-1]:
        a.tick_params(labelbottom=False)
    ax_bot = raxes[-1] if raxes else ax0
    ax_bot.set_xscale('log')
    ax_bot.set_xlabel(xlabel)
    if xlim:
        ax0.set_xlim(*xlim)
    if raxes:
        raxes[len(raxes) // 2].set_ylabel(r"$\Delta\log_{10} w'$")
    fig.align_ylabels([ax0] + raxes)
    _no_grid(ax0, *raxes)
    return fig, {'main': ax0, 'residuals': raxes}


def draw_eta(d, colours, width=PAGE_W, height=2.6, dchi2_max=25.0):
    """Left: total chi^2 of the evolution parameter (eps or eta) with the
    Delta chi^2 = 1 interval. Right: per-slice chi^2."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(width, height))
    model, eta, err_lo, err_hi, eg = evolution_summary(d)
    sym = rf'${EVOLUTION_SYMBOL[model]}$'
    eg, cg = np.asarray(eg), np.asarray(d['chi2_grid'])
    cmin = d['chi2_min']
    lo = eg[0] if err_lo is None else eta - err_lo
    hi = eg[-1] if err_hi is None else eta + err_hi
    a1.axvspan(lo, hi, color='0.88', lw=0, zorder=0)
    a1.plot(eg, cg, 'k-')
    a1.axhline(cmin + 1, color='grey', ls=':', lw=0.8)
    a1.axvline(eta, color='k', ls='--', lw=0.8)
    if cg.max() > cmin + dchi2_max:
        a1.set_ylim(cmin - 0.05 * dchi2_max, cmin + dchi2_max)
    a1.set(xlabel=sym, ylabel=r'$\chi^2$', xlim=(eg[0], eg[-1]))

    for mb in d['slices']:
        a2.plot(eg, d['chi2_grid_parts'][mb], color=colours.get(mb, 'k'),
                label=mb)
    a2.axvline(eta, color='k', ls='--', lw=0.8)
    a2.set(xlabel=sym, ylabel=r'$\chi^2_i$', xlim=(eg[0], eg[-1]))
    relabel_legend(a2, loc='upper right', ncol=2)
    _no_grid(a1, a2)
    fig.tight_layout()
    return fig, (a1, a2)


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------
def pm(v, e, nd=3):
    return rf'${v:.{nd}f} \pm {e:.{nd}f}$'


def asym(v, lo, hi, nd=3):
    up = rf'{{+{hi:.{nd}f}}}' if hi is not None else r'{>}'
    dn = rf'{{-{lo:.{nd}f}}}' if lo is not None else r'{>}'
    return rf'${v:.{nd}f}^{up}_{dn}$'


MADDOX_CAPTION = (r'Scaling test results for each magnitude slice. '
                  r'$\chi^2_0$ and $\chi^2_{\rm model}$ are the residual '
                  r'$\chi^2$ against zero offset and against the model '
                  r'prediction, including $n(z)$ errors; $N$ is the number '
                  r'of $\theta$ bins overlapping the reference.')
FIT_CAPTION = (r'Inferred $\xi(r)$ parameters and clustering evolution '
               r'parameter.')


def maddox_table(mprod, caption=MADDOX_CAPTION, label='tab:maddox'):
    rows = []
    for s in mprod['slices']:
        st = s['strip']
        lab = mag_label(s['label']) + (' (ref.)' if s['is_ref'] else '')
        cells = [lab, pm(s['D_ratio'], s['D_ratio_err'])]
        if st is None:
            cells += ['--'] * 4
        else:
            cells += [pm(st['mean_resid'], st['mean_resid_err']),
                      f"{st['chi2_vs_zero']:.1f}",
                      f"{st['chi2_vs_model']:.1f}",
                      f"{st['n']}"]
        rows.append(' & '.join(cells) + r' \\')
    return '\n'.join([
        r'\begin{table}', r'\centering',
        rf'\caption{{{caption}}}', rf'\label{{{label}}}',
        r'\begin{tabular}{lccccc}', r'\hline',
        r"Slice & $D/D_{\rm ref}$ & $\langle\Delta\log_{10}w'\rangle$ "
        r"& $\chi^2_{\rm 0}$ & $\chi^2_{\rm model}$ & $N$ \\",
        r'\hline', *rows, r'\hline',
        r'\end{tabular}', r'\end{table}'])


def fit_table(mprod, eprod=None, caption=FIT_CAPTION, label='tab:xi_eta'):
    f = mprod['fit']
    rows = [rf"Reference slice & {mag_label(f['ref_bin'])} \\"]
    if f.get('xi_model') == 'power_law':
        rows += [
            rf"$\gamma$ & {pm(f['gamma1'], f['gamma1_err'])} \\",
            rf"$r_0$ [$h^{{-1}}$ Mpc] & {pm(f['r0'], f['r0_err'], 2)} \\"]
    else:
        rows += [
            rf"$\gamma_1$ & {pm(f['gamma1'], f['gamma1_err'])} \\",
            rf"$\gamma_2$ & {pm(f['gamma2'], f['gamma2_err'])} \\",
            rf"$\xi(r_{{\rm b}})$ & {pm(f['xi_b'], f['xi_b_err'])} \\",
            rf"$r_{{\rm b}}$ [$h^{{-1}}$ Mpc] & "
            rf"{pm(f['r_break'], f['r_break_err_nz'], 2)} \\"]
    rows += [
        rf"$\chi^2/{{\rm dof}}$ ($\xi$ fit) & {f['chi2']:.1f}/{f['dof']} \\",
    ]
    if eprod is not None:
        model, v, lo, hi, _ = evolution_summary(eprod)
        sym = EVOLUTION_SYMBOL[model]
        rows += [
            rf"${sym}$ & {asym(v, lo, hi)} \\",
            rf"$\chi^2/{{\rm dof}}$ (${sym}$ fit) & "
            rf"{eprod['chi2_min']:.1f}/{eprod['dof']} \\"]
    return '\n'.join([
        r'\begin{table}', r'\centering',
        rf'\caption{{{caption}}}', rf'\label{{{label}}}',
        r'\begin{tabular}{lc}', r'\hline', r'Parameter & Value \\',
        r'\hline', *rows, r'\hline', r'\end{tabular}', r'\end{table}'])


def write_tables(res, path, mkey, ekey=None, verbose=True):
    """Write the scaling-test and fit tables to `path` (.tex)."""
    t1 = maddox_table(res[mkey])
    t2 = fit_table(res[mkey], res.get(ekey) if ekey else None)
    with open(path, 'w') as fh:
        fh.write(t1 + '\n\n' + t2 + '\n')
    if verbose:
        print(t1, '\n\n', t2)
    return path


def print_summary(res, mkey, ekey=None):
    """Numbers you might want in a caption."""
    if ekey and ekey in res:
        e = res[ekey]
        model, v, lo, hi, _ = evolution_summary(e)
        fe = lambda v: 'n/a' if v is None else f"{v:.3f}"
        print(f"{model} = {v:.3f} -{fe(lo)} +{fe(hi)}, chi2/dof = "
              f"{e['chi2_min']:.1f}/{e['dof']}")
    for s in res[mkey]['slices']:
        st = s['strip']
        extra = '' if st is None else (f", <dlog w'> = {st['mean_resid']:+.3f}"
                                       f" +- {st['mean_resid_err']:.3f}")
        print(f"{s['label']:>13}: D/D_ref = {s['D_ratio']:.3f} "
              f"+- {s['D_ratio_err']:.3f}{extra}")


# ---------------------------------------------------------------------------
# Re-draw everything from a saved pickle
# ---------------------------------------------------------------------------
def make_all(res, plot_dir, tag='WWC', use_tex=True, cmap='inferno',
             maddox_kw=None, show=False):
    """Re-draw n(z), xi fit, Maddox test and eta chi^2 and write the tables.
    Products are looked up as nz, xi_fit_<tag>, maddox_<tag> and
    eps_<tag> (or eta_<tag>)."""
    use_mnras_style(use_tex)
    os.makedirs(plot_dir, exist_ok=True)
    labels = []
    if 'nz' in res:
        labels += [s['label'] for s in res['nz']['slices']]
    mkey, xkey = f'maddox_{tag}', f'xi_fit_{tag}'
    ekey = next((k for k in (f'eps_{tag}', f'eta_{tag}') if k in res),
                f'eps_{tag}')
    if mkey in res:
        labels += [s['label'] for s in res[mkey]['slices']]
    colours = slice_colours(labels, cmap=cmap)
    out = os.path.join
    written = []
    if 'nz' in res:
        fig, _ = draw_nz(res['nz'], colours)
        fig.savefig(out(plot_dir, 'nz.pdf')); written.append('nz.pdf')
    if xkey in res:
        fig, _ = draw_xi_fit(res[xkey])
        fig.savefig(out(plot_dir, f'{xkey}.pdf')); written.append(f'{xkey}.pdf')
    if mkey in res:
        fig, _ = draw_maddox(res[mkey], colours, **(maddox_kw or {}))
        fig.savefig(out(plot_dir, f'{mkey}.pdf')); written.append(f'{mkey}.pdf')
    if ekey in res:
        fig, _ = draw_eta(res[ekey], colours)
        fig.savefig(out(plot_dir, f'{ekey}.pdf')); written.append(f'{ekey}.pdf')
    if mkey in res:
        write_tables(res, out(plot_dir, 'maddox_tables.tex'), mkey,
                     ekey if ekey in res else None)
        written.append('maddox_tables.tex')
        print_summary(res, mkey, ekey)
    print('wrote', ', '.join(written), 'to', plot_dir)
    if show:
        plt.show()
    else:
        plt.close('all')
    return written


#if __name__ == '__main__':
#    import argparse
#    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
#    ap.add_argument('pickle')
#    ap.add_argument('plot_dir', nargs='?')
#    ap.add_argument('--tag', default='WWC')
#    a = ap.parse_args()
##    ap.add_argument('--no-tex', action='store_true')
##    res = load_results(a.pickle)
#    print(sorted(res))
#    if 'meta' in res:
#        print(res['meta']['evolution'], '|', res['meta']['lf_name'])
#    make_all(res, a.plot_dir or os.path.dirname(os.path.abspath(a.pickle)),
#             tag=a.tag, use_tex=not a.no_tex)

import os
import json


"""Maddox-style Limber scaling test with n(z) from an evolving Schechter LF.

xi(r) is inferred from a reference slice (Maddox et al. 1996); every slice's
n(z) is forward-modelled from a luminosity function, and the LF parameter
errors are propagated into every fit, band and chi^2. A chi^2 minimisation
for the clustering-evolution parameter (eps by default) is included.

1. n(z) per apparent-magnitude slice
-----------------------------------
    dN/dz (m_lo <= Z < m_hi) = [n(<M(m_hi), z) - n(<M(m_lo), z)] dV/dz
    n(<M, z) = phi*(z) Gamma(alpha + 1, 10^{0.4 (M*(z) - M)})
    M*(z)    = M*_0 - Q z,     phi*(z) = phi*_0 10^{0.4 P z}
    M        = m - DM(z) - K(z),   K = 0 (by default)
with M clipped to [Mmin, Mmax] (the range the LF was fitted over). phi*_0
cancels in p(z) = N / int N, but P, Q, M*, alpha do not.

2. LF errors
------------
n_lf_draws parameter vectors are drawn from N(p_LF, C_LF). The SAME draw is
used for every slice, so slice-to-slice correlations of the n(z) errors are
kept. For each draw the reference xi(r) is refitted, so n(z) errors that move
all slices together largely cancel. The xi parameter covariance is
    C_tot = C_stat(central n(z)) + Cov_k[params_k]          (law of total var.)

3. xi(r) model: continuous double power law, hinge fixed in angle at the
reference depth (r_b = radians(theta_break) * D_ref).
    w(theta) = int dz p(z)^2 (dz/dx) wp(x theta, z)
    wp(rp)   = 2 int_0^inf xi(sqrt(rp^2 + u^2)) du   (analytic)
r_b and the xi parameters refer to comoving separations at z_ref.

4. Clustering evolution (default: eps, Maddox et al. 1996 eqn 35a)
-----------------------------------------------------------------
With s(z) = (1+z)/(1+z_ref):
  eps (default): the shape of xi is fixed in PROPER coordinates and its
    amplitude falls as (1+z)^-(3+eps) (Groth & Peebles 1977):
        xi(r_c, z)  = s^-(3+eps) xi(r_c / s, z_ref)
        wp(rp, z)   = s^-(2+eps) wp(rp / s, z_ref)
    so each power-law piece r^-gamma evolves as s^(gamma - 3 - eps) and the
    break moves outwards in comoving r with (1+z). eps = 0 is stable
    clustering, eps = gamma - 3 is fixed in comoving coordinates.
  eta: the shape is fixed in COMOVING coordinates,
        xi(r_c, z) = s^-eta xi(r_c, z_ref),
    the same factor for every slope (eta = 3 + eps - gamma only for a single
    power law).
fit_evolution() refits xi(r) to the reference at every value and minimises
chi^2 of the other slices against their Limber predictions.

5. Scaling (Bandi et al. 2026, two slopes)
------------------------------------------
    L_k       = log10[ B_i(gamma_k) / B_ref(gamma_k) ],  k = 1, 2
    B(gamma)  = int dz p^2 (dz/dx) A(z) s(z)^(gamma-1) x^(1-gamma)
    dlogtheta = (L_1 - L_2) / (gamma_2 - gamma_1)
    dlogw     = (1 - gamma_1) dlogtheta - L_1     (printed_sign=False)
    theta' = 10^dlogtheta theta,   w' = 10^dlogw w
A(z) s^(gamma-1) is the evolution factor of a slope-gamma piece (s^(gamma-3-
eps) for eps, s^-eta for eta), so each slope gets its own factor under eps.
If |gamma_2 - gamma_1| < min_dgamma the code falls back to single-slope
scaling at the mean slope.

Errors
------
Data errors are DIAGONAL: only 'varxi' is read; any stored 'cov' is ignored.
Model uncertainties (LF n(z) draws + xi-fit errors) are added as the sample
covariance over joint draws. Because that is added to a strictly positive
diagonal, the total is always invertible: chi^2 = r^T C^-1 r is solved
directly, with no eigenmode cuts and no Hartlap factor.

Outputs
-------
Every plot_* method (and fit_evolution) stores what it draws in self.products[name]
and draws it with maddox_figures (MNRAS layout). With plot_dir set, figures
are saved there as <name>.pdf; write_tables() writes the LaTeX tables and
save_products() pickles everything for re-drawing with
`python maddox_figures.py results.pkl`.

Units: r, rp, x in Mpc/h; LF in h=1 units (H0 = 100), M - 5 log h.
"""

import os
import re
import math
import numpy as np
from scipy.special import (beta as _beta, betainc as _betainc, gammaln,
                           gamma as _gamma, gammaincc, exp1)
from scipy.optimize import least_squares, minimize_scalar, brentq
#from maddox_figures import (save_results, percentiles, slice_colours,
#                            use_mnras_style, draw_nz, draw_xi_fit,
#                            draw_maddox, draw_eta, write_tables,
#                            print_summary)

_trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
_LN10 = math.log(10.0)

# ---------------------------------------------------------------------------
# Luminosity function
# ---------------------------------------------------------------------------
# AASDH GAMA-III VISTA Z LF (0.002 < z < 0.5, rest frame z0 = 0, H0 = 100,
# Om = 0.3, OL = 0.7). sch_params = (M*, alpha, phi*), with P, Q evolution.
AASDH_GAMA_LF = dict(Mstar=-21.814943193345457, alpha=-1.3166859304357672,
                     phistar=0.004938332759020672, P=1.625,
                     Q=-0.07874999999999996, Mmin=-24.25, Mmax=-13.5)
AASDH_GAMA_LF_ERR = dict(Mstar=0.024634477605220813,
                         alpha=0.015264093920413767,
                         phistar=0.00032219295953732894,
                         P=0.5750000000000001, Q=0.275)


def upper_gamma(s, x):
    """Unnormalised upper incomplete gamma Gamma(s, x); valid for s <= 0 via
    Gamma(s, x) = [Gamma(s+1, x) - x^s e^-x] / s."""
    x = np.asarray(x, float)
    if s > 0:
        return _gamma(s) * gammaincc(s, x)
    if s == 0:
        return exp1(x)
    return (upper_gamma(s + 1, x) - x ** s * np.exp(-x)) / s


class SchechterLF:
    """Schechter LF with M*(z) = M*_0 - Q z, phi*(z) = phi*_0 10^(0.4 P z).

    errors: dict of 1-sigma errors keyed by 'Mstar', 'alpha', 'phistar',
    'P', 'Q' (missing -> 0). corr: optional 5x5 correlation matrix in that
    order (default: independent)."""

    NAMES = ('Mstar', 'alpha', 'phistar', 'P', 'Q')

    def __init__(self, Mstar, alpha, phistar, P=0.0, Q=0.0, Mmin=-np.inf,
                 Mmax=np.inf, errors=None, corr=None, name='LF'):
        self.p0 = np.array([Mstar, alpha, phistar, P, Q], float)
        self.Mmin, self.Mmax, self.name = Mmin, Mmax, name
        errors = errors or {}
        self.err = np.array([float(errors.get(n, 0.0)) for n in self.NAMES])
        self.corr = np.eye(5) if corr is None else np.asarray(corr, float)

    @property
    def cov(self):
        return self.corr * np.outer(self.err, self.err)

    def draws(self, n, rng):
        """n parameter vectors from N(p0, cov); phi* <= 0 or alpha <= -2
        rows are redrawn."""
        out = rng.multivariate_normal(self.p0, self.cov, n)
        for _ in range(100):
            bad = (out[:, 2] <= 0) | (out[:, 1] <= -2)
            if not bad.any():
                break
            out[bad] = rng.multivariate_normal(self.p0, self.cov, bad.sum())
        return out

    @staticmethod
    def n_brighter(Mlim, z, p):
        """Comoving density [h^3 Mpc^-3] of galaxies with M < Mlim at z."""
        Mstar, alpha, phistar, P, Q = p
        ms = Mstar - Q * z
        return phistar * 10 ** (0.4 * P * z) * upper_gamma(
            alpha + 1, 10 ** (0.4 * (ms - Mlim)))

    def dNdz(self, z, mag_lo, mag_hi, distmod, dVdz, p=None, kcorr=0.0):
        """dN/dz per deg^2 for mag_lo <= m < mag_hi. distmod and dVdz
        [(Mpc/h)^3 / deg^2] must be on the same grid as z."""
        p = self.p0 if p is None else p
        z = np.asarray(z, float)
        dmk = distmod + kcorr

        def n(m):
            return self.n_brighter(np.clip(m - dmk, self.Mmin, self.Mmax), z, p)
        return np.clip(n(mag_hi) - n(mag_lo), 0, None) * dVdz

    def sample_redshifts(self, mag_lo, mag_hi, n, rng, cosmo, zmax=4.0,
                         n_grid=4000, p=None):
        """Draw n galaxy redshifts in the slice (inverse CDF of dN/dz)."""
        zg = np.linspace(1e-4, zmax, n_grid)
        d = self.dNdz(zg, mag_lo, mag_hi, cosmo.distmod(zg),
                      cosmo.dVdz_deg2(zg), p)
        c = np.concatenate([[0], np.cumsum(0.5 * (d[1:] + d[:-1])
                                           * np.diff(zg))])
        return np.interp(rng.random(n) * c[-1], c, zg)


def aasdh_gama_lf():
    """The AASDH GAMA LF with its quoted errors (k-correction = 0)."""
    kw = dict(AASDH_GAMA_LF)
    return SchechterLF(**kw, errors=AASDH_GAMA_LF_ERR, name='AASDH GAMA LF')


# ---------------------------------------------------------------------------
_BIN_EDGE_RE = re.compile(r'([\d.]+)\s*<\s*Z\s*<\s*([\d.]+)', re.IGNORECASE)


def _parse_bin_edges(bin_str):
    m = _BIN_EDGE_RE.search(str(bin_str))
    return (float(m.group(1)), float(m.group(2))) if m else None


class _DefaultFlatLCDM:
    """Flat LCDM in h=1 units (H0 = 100): distances in Mpc/h."""

    def __init__(self, H0=100.0, Om0=0.3):
        from astropy.cosmology import FlatLambdaCDM
        from astropy import units as u
        self._cosmo = FlatLambdaCDM(H0=H0, Om0=Om0)
        self._u = u
        self._c = 299792.458

    def dc(self, z):
        return self._cosmo.comoving_distance(z).value

    def dxdz(self, z):
        return self._c / self._cosmo.H(z).value

    def distmod(self, z):
        return self._cosmo.distmod(z).value

    def dVdz_deg2(self, z):
        u = self._u
        return self._cosmo.differential_comoving_volume(z).to(
            u.Mpc ** 3 / u.deg ** 2).value


def _s_of_z(z, z_ref):
    return (1.0 + np.asarray(z, float)) / (1.0 + z_ref)


# An evolution F is a callable giving the projected amplitude A(z), with
# optional attributes: stretch(z) (default 1), model, value, z_ref, label.
#     wp(rp, z) = A(z) wp_ref(rp / stretch(z))
def make_epsilon_evolution(eps, z_ref=0.0):
    """eps model (Maddox+1996 eqn 35a): xi shape fixed in proper coordinates,
    xi(r_c, z) = s^-(3+eps) xi_ref(r_c/s) -> wp = s^-(2+eps) wp_ref(rp/s)."""
    F = lambda z: _s_of_z(z, z_ref) ** (-(2.0 + eps))
    F.stretch = lambda z: _s_of_z(z, z_ref)
    F.model, F.value, F.z_ref = 'eps', float(eps), float(z_ref)
    F.label = f"eps = {eps:.3g} (proper coords, z_ref = {z_ref:.3g})"
    return F


def make_eta_evolution(eta, z_ref=0.0):
    """eta model: xi shape fixed in comoving coordinates,
    xi(r_c, z) = s^-eta xi_ref(r_c)."""
    F = lambda z: _s_of_z(z, z_ref) ** (-eta)
    F.model, F.value, F.z_ref = 'eta', float(eta), float(z_ref)
    F.label = f"eta = {eta:.3g} (comoving coords, z_ref = {z_ref:.3g})"
    return F


EVOLUTION_MODELS = {'eps': make_epsilon_evolution, 'eta': make_eta_evolution}
EVOLUTION_SYMBOL = {'eps': r'\epsilon', 'eta': r'\eta'}


def evolution_summary(e):
    """(model, value, err_lo, err_hi, grid) of an evolution-fit product;
    also reads the older kind='eta' products."""
    if e.get('kind') == 'eta' and 'model' not in e:
        return 'eta', e['eta'], e['eta_err_lo'], e['eta_err_hi'], e['eta_grid']
    return (e['model'], e['value'], e['err_lo'], e['err_hi'], e['grid'])


# ---------------------------------------------------------------------------
# Error utilities (diagonal data errors)
# ---------------------------------------------------------------------------

def result_w_var(result):
    """(theta_deg, w, var) for one result dict, var = columns['varxi']."""
    cols = result['columns']
    th = np.exp(np.asarray(cols['meanlogr'], float))
    w = np.asarray(cols['xi'], float)
    var = np.asarray(cols['varxi'], float)
    if var.shape != w.shape:
        raise ValueError(f"varxi has shape {var.shape}, xi has {w.shape}.")
    return th, w, var


def _chi2(r, C):
    """r^T C^-1 r; C is a variance vector or a positive-definite matrix."""
    r, C = np.asarray(r, float), np.asarray(C, float)
    if C.ndim == 1:
        return float(np.sum(r ** 2 / C))
    return float(r @ np.linalg.solve(C, r))


def _gls_mean(r, C):
    """Weighted mean of r (and its error) for variance vector / matrix C."""
    r, C = np.asarray(r, float), np.asarray(C, float)
    one = np.ones(len(r))
    Ci1 = one / C if C.ndim == 1 else np.linalg.solve(C, one)
    var = 1.0 / float(one @ Ci1)
    return var * float(Ci1 @ r), math.sqrt(var)


def _sample_cov(X):
    """Sample covariance of the rows of X (n_draw x n); zeros if < 2 rows."""
    X = np.atleast_2d(X)
    if X.shape[0] < 2:
        return np.zeros((X.shape[1], X.shape[1]))
    return np.atleast_2d(np.cov(X, rowvar=False))


def _interp_matrix(x, xp):
    xp = np.asarray(xp, float)
    if len(xp) < 2:
        raise ValueError("Need >= 2 reference points to interpolate.")
    j = np.clip(np.searchsorted(xp, x, side='right') - 1, 0, len(xp) - 2)
    f = (x - xp[j]) / (xp[j + 1] - xp[j])
    M = np.zeros((len(x), len(xp)))
    rows = np.arange(len(x))
    M[rows, j] = 1.0 - f
    M[rows, j + 1] = f
    return M


def combine_region_results(results, regions=('WWN', 'WWS'),
                           weights='inverse_variance', area=None,
                           region_key='region', combined_label=None,
                           bin_tol=0.05, verbose=True):
    """Combine per-region w(theta) bin by bin (regions independent).
    weights: 'inverse_variance', 'area' (pass area dict) or 'equal'."""
    regions = tuple(regions)
    label = combined_label or '+'.join(regions)
    if weights == 'area':
        if not area or any(r not in area for r in regions):
            raise ValueError("weights='area' needs area={region: area, ...} "
                             "for every region.")
    elif weights not in ('inverse_variance', 'equal'):
        raise ValueError(f"Unknown weights '{weights}'.")

    groups = {}
    for res in results:
        sel = res.get('selection', {})
        reg = sel.get(region_key)
        if reg not in regions:
            continue
        key = tuple(sorted((str(k), str(v)) for k, v in sel.items()
                           if k != region_key))
        groups.setdefault(key, {}).setdefault(reg, res)

    out = []
    for key, by_reg in sorted(groups.items()):
        if set(by_reg) != set(regions):
            if verbose:
                print(f"  combine: skipping {dict(key)} - missing "
                      f"{sorted(set(regions) - set(by_reg))}")
            continue
        parts = [result_w_var(by_reg[r]) for r in regions]
        lmr = np.array([np.asarray(by_reg[r]['columns']['meanlogr'], float)
                        for r in regions])
        nb = len(parts[0][1])
        if any(len(p[1]) != nb for p in parts):
            raise ValueError(f"Bin counts differ between regions for "
                             f"{dict(key)}.")
        dl = np.max(np.abs(lmr - lmr[0]))
        if dl > bin_tol and verbose:
            print(f"  combine: WARNING meanlogr differs by up to {dl:.3f} "
                  f"(ln deg) between regions for {dict(key)} - check binning.")
        ws = np.array([p[1] for p in parts])
        vs = np.array([p[2] for p in parts])
        good = np.isfinite(ws) & np.isfinite(vs) & (vs > 0)

        if weights == 'inverse_variance':
            a = np.where(good, 1.0 / np.where(good, vs, 1.0), 0.0)
        elif weights == 'area':
            a = np.where(good, np.array([[float(area[r])] * nb
                                         for r in regions]), 0.0)
        else:
            a = np.where(good, 1.0, 0.0)
        norm = a.sum(0)
        bad = norm <= 0
        a = a / np.where(bad, 1.0, norm)
        wc = np.sum(a * np.where(good, ws, 0.0), axis=0)
        vc = np.sum(a ** 2 * np.where(good, vs, 0.0), axis=0)
        lmr_c = np.where(bad, lmr.mean(0), np.sum(a * lmr, axis=0))
        wc[bad], vc[bad] = np.nan, np.nan

        sel = dict(by_reg[regions[0]]['selection'])
        sel[region_key] = label
        new = {'selection': sel,
               'columns': {'xi': wc.tolist(), 'varxi': vc.tolist(),
                           'meanlogr': lmr_c.tolist()},
               'combined_from': list(regions),
               'combine_weights': weights,
               'region_weights': {r: a[i].tolist()
                                  for i, r in enumerate(regions)}}
        if verbose:
            mean_a = ', '.join(f"{r}: {np.nanmean(a[i]):.2f}"
                               for i, r in enumerate(regions))
            print(f"  combine [{weights}] {sel.get('survey_depth', dict(key))}"
                  f": mean weights {mean_a}")
        out.append(new)
    return out


# ---------------------------------------------------------------------------
# xi(r): continuous double power law
# ---------------------------------------------------------------------------

def xi_double_power_law(r, ln_xib, g1, g2, r_break):
    lr = np.log(np.asarray(r, float) / r_break)
    return np.exp(ln_xib - np.where(lr < 0, g1, g2) * lr)


def wp_double_power_law(rp, ln_xib, g1, g2, r_break):
    """Exact wp(rp) for the continuous double power law (gamma_1,2 > 1)."""
    if g1 <= 1 or g2 <= 1:
        raise ValueError("wp formula invalid for gamma <= 1.")
    rp = np.asarray(rp, float)
    xib = math.exp(ln_xib)
    a1, a2 = 0.5 * (g1 - 1), 0.5 * (g2 - 1)
    tb = np.minimum((rp / r_break) ** 2, 1.0)
    outer = xib * r_break ** g2 * rp ** (1 - g2) * _beta(a2, 0.5)
    inner = xib * r_break ** g1 * rp ** (1 - g1) * _beta(a1, 0.5)
    return outer * _betainc(a2, 0.5, tb) + inner * (1 - _betainc(a1, 0.5, tb))


class LimberKernel:
    """weight(z) = p(z)^2 (dz/dx) A(z);
    w(theta) = int dz weight wp_ref(x theta / s(z)).

    A(z) and s(z) come from the evolution (see make_epsilon_evolution);
    xr = x / s is the distance in reference-epoch comoving units, which is
    what separations are compared with r_b and the xi parameters in."""

    def __init__(self, z, x, dzdx, p, amp=1.0, stretch=1.0):
        self.z, self.x = z, x
        self.weight = np.asarray(p, float) ** 2 * dzdx * amp
        self.s = np.broadcast_to(np.asarray(stretch, float), np.shape(z))
        self.xr = x / self.s

    def w_theta(self, theta_deg, params, r_break):
        rp = np.radians(np.atleast_1d(theta_deg))[:, None] * self.xr[None, :]
        wp = wp_double_power_law(rp, *params, r_break)
        return _trapz(self.weight[None, :] * wp, self.z, axis=1)

    def powerlaw_amplitude(self, gamma):
        """B(gamma) = int weight xr^(1-gamma) dz (Maddox+96 eqn 35a)."""
        return _trapz(self.weight * self.xr ** (1 - gamma), self.z)

    def characteristic_depth(self, gamma):
        m = self.powerlaw_amplitude(gamma) / _trapz(self.weight, self.z)
        return m ** (1.0 / (1.0 - gamma))

    def x_quantile(self, q):
        c = np.concatenate([[0.0], np.cumsum(
            0.5 * (self.weight[1:] + self.weight[:-1]) * np.diff(self.z))])
        return float(np.interp(q * c[-1], c, self.xr))

    def frac_outside(self, theta_deg, r_lo, r_hi):
        rp = np.radians(np.atleast_1d(theta_deg))[:, None] * self.xr[None, :]
        out = (rp < r_lo) | (rp > r_hi)
        return (_trapz(self.weight[None, :] * out, self.z, axis=1)
                / _trapz(self.weight, self.z))


class ExactKernel(LimberKernel):
    """Exact (non-Limber) projection, as in the Maddox+96 eqn 31 / w_lum_Nz
    scripts:

        w(theta) = int int p(z1) p(z2) xi(r12, zbar) dz1 dz2
        r12^2    = x1^2 + x2^2 - 2 x1 x2 cos(theta),  zbar = (z1 + z2)/2

    with p normalised. The evolution is applied at zbar:
    xi(r, z) = [A(z)/s(z)] xi_ref(r / s(z)) for an evolution with projected
    amplitude A and stretch s (see make_epsilon_evolution).

    Integrated over xbar = (x1+x2)/2 (linear grid) and |Delta| = |x2 - x1|
    (log grid, the integrand is symmetric in Delta). powerlaw_amplitude,
    characteristic_depth, x_quantile and frac_outside are inherited from
    LimberKernel: the Bandi/Maddox scaling shifts are Limber (w_a) in both
    scripts."""

    def __init__(self, z, x, dzdx, p, amp=1.0, stretch=1.0, evolution=None,
                 n_xbar=300, n_delta=200, delta_min=1e-3):
        super().__init__(z, x, dzdx, p, amp, stretch)
        q = np.asarray(p, float) * dzdx                     # p(z) dz/dx
        on = np.flatnonzero(q > 1e-8 * q.max())
        xlo, xhi = x[max(on[0] - 1, 0)], x[min(on[-1] + 1, len(x) - 1)]
        xb = np.linspace(xlo, xhi, n_xbar)
        dl = np.geomspace(delta_min, xhi - xlo, n_delta)
        x1 = xb[:, None] - 0.5 * dl[None, :]
        x2 = xb[:, None] + 0.5 * dl[None, :]
        qi = lambda xx: np.interp(xx, x, q, left=0.0, right=0.0)
        zi = lambda xx: np.interp(xx, x, z)
        zbar = 0.5 * (zi(x1) + zi(x2))
        if evolution is None:
            a_xi, st = np.ones_like(zbar), np.ones_like(zbar)
        else:
            sfun = getattr(evolution, 'stretch', None)
            st = (np.ones_like(zbar) if sfun is None
                  else np.asarray(sfun(zbar), float))
            a_xi = np.asarray(evolution(zbar), float) / st
        # factor 2: Delta < 0 mirrors Delta > 0
        self._ex = dict(xb=xb, dl=dl, x1=x1, x2=x2, st=st,
                        wq=2.0 * qi(x1) * qi(x2) * a_xi)

    def w_theta(self, theta_deg, params, r_break):
        e = self._ex
        out = []
        for t in np.radians(np.atleast_1d(theta_deg)):
            r12 = np.sqrt(np.maximum(e['x1'] ** 2 + e['x2'] ** 2 - 2.0 * e['x1']
                                     * e['x2'] * math.cos(t), 1e-300))
            f = e['wq'] * xi_double_power_law(r12 / e['st'], *params, r_break)
            # [0, delta_min] piece: integrand ~ constant there
            inner = _trapz(f, e['dl'], axis=1) + f[:, 0] * e['dl'][0]
            out.append(_trapz(inner, e['xb']))
        return np.array(out)


PROJECTIONS = ('limber', 'exact')
XI_MODELS = ('double', 'power_law')


def _selection_sort_key(result):
    sel = result.get('selection', {})
    return tuple(sorted((str(k), str(v)) for k, v in sel.items()))


_G_BOUNDS = ([-20, 1.05, 1.05], [10, 4.0, 6.0])


# ---------------------------------------------------------------------------
class AngularClusteringPlots:
    def __init__(self, clustering_results, num_panels=1, lf=None,
                 include_nz_errors=True, n_lf_draws=200, kcorr=0.0,
                 plot_dir=None, mag_bin_key='survey_depth', cosmo=None,
                 evolution=None, zmin=1e-3, zmax=3.0, n_z=600, rng_seed=42,
                 band_alpha=0.3, cmap='inferno', mnras_style=True,
                 use_tex=True, projection='limber', xi_model='double'):
        """clustering_results: list of dicts with 'selection' and 'columns'
        (meanlogr [ln deg], xi = w(theta), varxi). Any 'cov' is ignored.

        lf               : SchechterLF (default: AASDH GAMA LF with errors).
        include_nz_errors: propagate LF parameter errors into the n(z).
        n_lf_draws       : number of LF parameter draws.
        kcorr            : K-correction, scalar or callable K(z) (default 0).
        plot_dir         : directory for figures/tables (None: don't save).
        evolution        : make_epsilon_evolution / make_eta_evolution
                           output, or None for no evolution.
        mnras_style      : apply the MNRAS rcParams (use_tex -> LaTeX text).
        projection       : 'limber' (default) or 'exact' (non-Limber double
                           integral over z1, z2, as in the Maddox+96 /
                           w_lum_Nz scripts; slower).
        xi_model         : 'double' (default: continuous double power law)
                           or 'power_law' (single power law (r0/r)^gamma,
                           as in the Maddox+96 scripts).
        """
        if projection not in PROJECTIONS:
            raise ValueError(f"projection must be one of {PROJECTIONS}")
        if xi_model not in XI_MODELS:
            raise ValueError(f"xi_model must be one of {XI_MODELS}")
        self.projection, self.xi_model = projection, xi_model
        self.clustering_results = list(clustering_results)
        self.plot_dir = plot_dir
        if plot_dir:
            os.makedirs(plot_dir, exist_ok=True)
        self.mag_bin_key = mag_bin_key
        self.selections_per_panel = {p: [] for p in range(num_panels)}
        self.cosmo = cosmo if cosmo is not None else _DefaultFlatLCDM()
        self.lf = lf if lf is not None else aasdh_gama_lf()
        self.include_nz_errors = bool(include_nz_errors and n_lf_draws > 1
                                      and np.any(self.lf.err > 0))
        self.n_lf_draws = int(n_lf_draws) if self.include_nz_errors else 0
        self.rng = np.random.default_rng(rng_seed)
        self.band_alpha = band_alpha
        self.cmap = cmap
        if mnras_style:
            use_mnras_style(use_tex)

        self.z = np.linspace(zmin, zmax, n_z)
        self._x = np.asarray(self.cosmo.dc(self.z), float)
        self._dzdx = 1.0 / np.asarray(self.cosmo.dxdz(self.z), float)
        self._dm = np.asarray(self.cosmo.distmod(self.z), float)
        self._dV = np.asarray(self.cosmo.dVdz_deg2(self.z), float)
        self._K_of_z = (np.asarray(kcorr(self.z), float) if callable(kcorr)
                        else float(kcorr))
        # one set of LF draws, shared by all slices (keeps correlations)
        self._lf_draws = (self.lf.draws(self.n_lf_draws, self.rng)
                          if self.include_nz_errors else np.empty((0, 5)))
        self._pz = {}
        self._kernels = {}
        self._xi = None
        self.products = {}
        self.set_evolution(evolution)

    # -----------------------------------------------------------------
    @property
    def colours(self):
        """One colour per magnitude slice, the same in every figure."""
        labels = [r.get('selection', {}).get(self.mag_bin_key)
                  for r in self.clustering_results]
        return slice_colours([l for l in labels
                              if l is not None and _parse_bin_edges(l)],
                             cmap=self.cmap)

    def set_evolution(self, evolution):
        """Set F(z) (None -> 1). Clears kernels and the stored xi fit."""
        self.evolution = evolution
        self._evo_label = ('no evolution' if evolution is None else
                           getattr(evolution, 'label', 'custom F(z)'))
        self._amp = (1.0 if evolution is None
                     else np.asarray(evolution(self.z), float))
        st = getattr(evolution, 'stretch', None)
        self._stretch = 1.0 if st is None else np.asarray(st(self.z), float)
        self._kernels = {}
        self._xi = None

    def combine_regions(self, regions=('WWN', 'WWS'),
                        weights='inverse_variance', area=None,
                        combined_label=None, **kw):
        new = combine_region_results(self.clustering_results, regions,
                                     weights=weights, area=area,
                                     combined_label=combined_label, **kw)
        label = combined_label or '+'.join(regions)
        self.clustering_results = [
            r for r in self.clustering_results
            if r.get('selection', {}).get('region') != label] + new
        return new

    def assign_results_to_panel(self, panel_index, selection_filters):
        def ok(sel):
            for k, allowed in selection_filters.items():
                v = sel.get(k)
                if (v not in allowed) if isinstance(allowed, list) \
                        else (v != allowed):
                    return False
            return True
        self.selections_per_panel[panel_index].extend(
            r for r in self.clustering_results if ok(r.get('selection', {})))

    # ---------------------------- n(z) -------------------------------
    def _nz(self, mag_bin):
        """{'p': central p(z), 'draws': (n_draw, n_z), 'zmed', 'tail'}."""
        if mag_bin in self._pz:
            return self._pz[mag_bin]
        edges = _parse_bin_edges(mag_bin)
        if edges is None:
            raise ValueError(f"Cannot parse magnitude edges from '{mag_bin}'.")
        lo, hi = edges

        def norm(d):
            a = _trapz(d, self.z)
            if not a > 0:
                raise ValueError(f"Empty n(z) for {mag_bin}.")
            return d / a

        dN = self.lf.dNdz(self.z, lo, hi, self._dm, self._dV,
                          kcorr=self._K_of_z)
        p = norm(dN)
        draws = np.array([norm(self.lf.dNdz(self.z, lo, hi, self._dm,
                                            self._dV, q, self._K_of_z))
                          for q in self._lf_draws]).reshape(-1, len(self.z))
        # fraction of the slice beyond the grid
        ze = np.linspace(self.z[-1], 8.0, 400)
        Ke = self._K_of_z if np.isscalar(self._K_of_z) else self._K_of_z[-1]
        de = self.lf.dNdz(ze, lo, hi, self.cosmo.distmod(ze),
                          self.cosmo.dVdz_deg2(ze), kcorr=Ke)
        tail = _trapz(de, ze) / (_trapz(dN, self.z) + _trapz(de, ze))
        if tail > 1e-3:
            print(f"  WARNING: {100*tail:.2f}% of the {mag_bin} n(z) lies "
                  f"beyond zmax={self.z[-1]:g}; increase zmax.")
        c = np.concatenate([[0], np.cumsum(0.5 * (p[1:] + p[:-1])
                                           * np.diff(self.z))])
        zmed = float(np.interp(0.5 * c[-1], c, self.z))
        self._pz[mag_bin] = dict(p=p, draws=draws, zmed=zmed, tail=tail)
        return self._pz[mag_bin]

    def _kernel(self, mag_bin, k=None):
        key = (mag_bin, k)
        if key not in self._kernels:
            nz = self._nz(mag_bin)
            p = nz['p'] if k is None else nz['draws'][k]
            if self.projection == 'exact':
                self._kernels[key] = ExactKernel(
                    self.z, self._x, self._dzdx, p, self._amp,
                    self._stretch, evolution=self.evolution)
            else:
                self._kernels[key] = LimberKernel(
                    self.z, self._x, self._dzdx, p, self._amp,
                    self._stretch)
        return self._kernels[key]

    def _bins_for_panel(self, panel_index):
        by_bin = {}
        for res in sorted(self.selections_per_panel.get(panel_index, []),
                          key=_selection_sort_key):
            sel = res.get('selection', {})
            mb = sel.get(self.mag_bin_key)
            if mb is None:
                continue
            if mb in by_bin:
                print(f"  WARNING: several results for '{mb}' in panel "
                      f"{panel_index} (e.g. regions "
                      f"{by_bin[mb]['selection'].get('region')} and "
                      f"{sel.get('region')}); using the first. Use "
                      f"combine_regions() to merge regions.")
                continue
            if _parse_bin_edges(mb) is None:
                print(f"  Skipping '{mb}': cannot parse magnitude edges.")
                continue
            by_bin[mb] = res
        bins = sorted(by_bin, key=lambda b: _parse_bin_edges(b)[0])
        return by_bin, bins

    # ------------------------- outputs --------------------------------
    def _store(self, name, product):
        product = dict(product)
        product['evolution'] = product.get('evolution', self._evo_label)
        self.products[name] = product
        return product

    def _finish(self, fig, name, filename=None):
        """Save fig as plot_dir/<name>.pdf (or `filename`; a path with a
        directory is used as-is). Nothing is saved without plot_dir unless
        filename has a directory."""
        if filename is None:
            if self.plot_dir is None:
                return None
            filename = f"{name}.pdf"
        path = (filename if os.path.dirname(filename)
                else os.path.join(self.plot_dir or '.', filename))
        fig.savefig(path)
        return path

    def metadata(self):
        """Run settings stored alongside the products."""
        import datetime
        return dict(kind='meta', created=datetime.datetime.now().isoformat(),
                    lf_name=self.lf.name,
                    lf_params=dict(zip(SchechterLF.NAMES, self.lf.p0)),
                    lf_errors=dict(zip(SchechterLF.NAMES, self.lf.err)),
                    lf_corr=self.lf.corr, Mmin=self.lf.Mmin,
                    Mmax=self.lf.Mmax,
                    include_nz_errors=self.include_nz_errors,
                    n_lf_draws=self.n_lf_draws,
                    lf_draws=self._lf_draws,
                    evolution=self._evo_label,
                    projection=self.projection, xi_model=self.xi_model,
                    z_grid=(float(self.z[0]), float(self.z[-1]), len(self.z)),
                    errors='diagonal varxi + LF/xi-fit model covariance',
                    cmap=self.cmap, band_alpha=self.band_alpha)

    def save_products(self, filename='maddox_results.pkl', names=None):
        """Pickle every stored product (or just `names`) plus run metadata.
        Re-draw with `python maddox_figures.py <pickle>`."""
        prods = (dict(self.products) if names is None
                 else {n: self.products[n] for n in names})
        prods['meta'] = self.metadata()
        path = (filename if os.path.dirname(filename)
                else os.path.join(self.plot_dir or '.', filename))
        return save_results(path, prods)

    def write_tables(self, maddox='maddox_p0', eta='eta_p0',
                     filename='maddox_tables.tex', verbose=True):
        """LaTeX tables of the scaling test and of the xi / eta fits."""
        path = (filename if os.path.dirname(filename)
                else os.path.join(self.plot_dir or '.', filename))
        ekey = eta if eta in self.products else None
        write_tables(self.products, path, maddox, ekey, verbose=verbose)
        if verbose:
            print_summary(self.products, maddox, ekey)
        return path

    # ---------------------------- plots -------------------------------
    def plot_nz(self, panel_index=0, bins=None, name='nz', filename=None,
                **plot_kw):
        """LF n(z) per slice; shaded 16-84% from the LF parameter errors."""
        if bins is None:
            _, bins = self._bins_for_panel(panel_index)
        slices = []
        for mb in bins:
            nz = self._nz(mb)
            slices.append(dict(label=mb, p=nz['p'], zmed=nz['zmed'],
                               tail=nz['tail'],
                               q=percentiles(nz['draws'])
                               if len(nz['draws']) else None))
        d = self._store(name, dict(kind='nz', lf_name=self.lf.name, z=self.z,
                                   has_errors=self.include_nz_errors,
                                   slices=slices))
        fig, ax = draw_nz(d, self.colours, **plot_kw)
        self._finish(fig, name, filename)
        return fig, ax

    # -------------------------- xi(r) fit -----------------------------
    @property
    def _n_xi_par(self):
        return 2 if self.xi_model == 'power_law' else 3

    def _fit_core(self, K, th, y, sy, fit_space, rb, p0=None):
        """Least-squares xi fit. Parameters are always returned as
        (ln xi(r_b), gamma_1, gamma_2); for xi_model='power_law' only
        (ln xi(r_b), gamma) are fitted and gamma_2 = gamma_1 (so r_b is just
        the pivot and the covariance has gamma_2 fully tied to gamma_1)."""
        pl = self.xi_model == 'power_law'
        full = (lambda q: np.array([q[0], q[1], q[1]])) if pl else np.asarray
        if fit_space == 'log':
            model = lambda q: np.log(K.w_theta(th, full(q), rb))
        else:
            model = lambda q: K.w_theta(th, full(q), rb)
        if p0 is None:
            g0 = 1.8
            unit = K.w_theta(th, (0.0, g0, g0), rb)
            wlin = np.exp(y) if fit_space == 'log' else y
            pos = wlin > 0
            p0 = np.array([np.median(np.log(wlin[pos]) - np.log(unit[pos])),
                           g0, g0])
        n = 2 if pl else 3
        lo, hi = np.array(_G_BOUNDS[0][:n]), np.array(_G_BOUNDS[1][:n])
        q0 = np.clip(np.asarray(p0, float)[:n], lo + 1e-6, hi - 1e-6)
        sol = least_squares(lambda q: (model(q) - y) / sy, q0,
                            bounds=(lo, hi))
        cov = np.linalg.pinv(sol.jac.T @ sol.jac)
        if pl:
            J = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
            cov = J @ cov @ J.T
        return full(sol.x), cov, float(np.sum(sol.fun ** 2))

    def fit_xi_from_reference(self, panel_index=0, ref_bin='18.5<Z<19.5',
                              theta_break_deg=1.1, gamma_scale=1.7,
                              theta_min=None, theta_max=None,
                              inflate_by_chi2=False, fit_space='linear',
                              n_draws=None, verbose=True):
        """Infer the double-power-law xi(r) from the reference w(theta),
        weighting each bin by 1/varxi.

        With LF errors on, xi is refitted for each of n_draws LF draws
        (default all) and the parameter covariance is
        C_stat + Cov(params over draws). n_draws=0 skips that step."""
        if fit_space not in ('linear', 'log'):
            raise ValueError("fit_space must be 'linear' or 'log'.")
        by_bin, bins = self._bins_for_panel(panel_index)
        if ref_bin not in by_bin:
            raise ValueError(f"ref_bin '{ref_bin}' not in {bins}")
        res_ref = by_bin[ref_bin]
        th_all, w_all, v_all = result_w_var(res_ref)
        keep = np.isfinite(w_all) & np.isfinite(v_all) & (v_all > 0)
        if fit_space == 'log':
            keep &= w_all > 0
        if theta_min is not None:
            keep &= th_all >= theta_min
        if theta_max is not None:
            keep &= th_all <= theta_max
        th, w, sig = th_all[keep], w_all[keep], np.sqrt(v_all[keep])
        if len(th) < 4:
            raise ValueError("Need >= 4 reference points to fit 3 parameters.")
        y, sy = (np.log(w), sig / w) if fit_space == 'log' else (w, sig)
        dof = len(th) - self._n_xi_par

        # central n(z)
        K = self._kernel(ref_bin)
        D_ref = K.characteristic_depth(gamma_scale)
        rb = math.radians(theta_break_deg) * D_ref
        pbest, pcov_stat, chi2 = self._fit_core(K, th, y, sy, fit_space, rb)
        if inflate_by_chi2 and chi2 / dof > 1:
            pcov_stat = pcov_stat * chi2 / dof

        # refit for every LF draw
        nd = self.n_lf_draws if n_draws is None else min(n_draws,
                                                         self.n_lf_draws)
        draw_fits = []
        for k in range(nd):
            Kk = self._kernel(ref_bin, k)
            rbk = math.radians(theta_break_deg) * \
                Kk.characteristic_depth(gamma_scale)
            pk, ck, c2k = self._fit_core(Kk, th, y, sy, fit_space, rbk,
                                         p0=pbest)
            if inflate_by_chi2 and c2k / dof > 1:
                ck = ck * c2k / dof
            draw_fits.append((k, pk, ck, rbk))
        if draw_fits:
            pcov_nz = _sample_cov(np.array([d[1] for d in draw_fits]))
            rb_err = float(np.std([d[3] for d in draw_fits]))
        else:
            pcov_nz, rb_err = np.zeros((3, 3)), 0.0
        pcov = pcov_stat + pcov_nz
        e_stat = np.sqrt(np.diag(pcov_stat))
        e_nz = np.sqrt(np.diag(pcov_nz))
        errs = np.sqrt(np.diag(pcov))
        ln_xib, g1, g2 = pbest
        fit = {'r_break': rb, 'r_break_err_nz': rb_err, 'params': pbest,
               'cov': pcov, 'cov_stat': pcov_stat, 'cov_nz': pcov_nz,
               'xi_b': math.exp(ln_xib),
               'xi_b_err': math.exp(ln_xib) * errs[0],
               'gamma1': g1, 'gamma1_err': errs[1],
               'gamma2': g2, 'gamma2_err': errs[2],
               'err_stat': e_stat, 'err_nz': e_nz,
               'chi2': chi2, 'dof': dof, 'n_points': len(th),
               'fit_space': fit_space, 'n_lf_draws': len(draw_fits),
               'xi_model': self.xi_model, 'projection': self.projection}
        if self.xi_model == 'power_law':
            # r0 = r_b xi_b^(1/gamma); stat error from the fit covariance,
            # n(z) error from the spread over LF draws (r_b moves per draw)
            J = np.array([1 / g1, -ln_xib / g1 ** 2, 0.0])
            r0 = rb * math.exp(ln_xib / g1)
            var = float(J @ pcov_stat @ J) * r0 ** 2
            if draw_fits:
                var += float(np.var([d[3] * math.exp(d[1][0] / d[1][1])
                                     for d in draw_fits]))
            fit.update(r0=r0, r0_err=math.sqrt(var))

        r_lo = math.radians(th.min()) * K.x_quantile(0.16)
        r_hi = math.radians(th.max()) * K.x_quantile(0.84)
        self._xi = dict(fit=fit, ref_bin=ref_bin, panel=panel_index,
                        theta_break_deg=theta_break_deg,
                        gamma_scale=gamma_scale, D_ref=D_ref,
                        theta=th, w=w, sig=sig, r_range=(r_lo, r_hi),
                        draw_fits=draw_fits,
                        opts=dict(theta_min=theta_min, theta_max=theta_max,
                                  inflate_by_chi2=inflate_by_chi2,
                                  fit_space=fit_space, n_draws=n_draws))
        if verbose:
            fmt = lambda i: (f"{pbest[i]:.3f} +- {errs[i]:.3f} "
                             f"(stat {e_stat[i]:.3f}, n(z) {e_nz[i]:.3f})")
            print(f"xi(r) inferred from {ref_bin} "
                  f"[region: {res_ref['selection'].get('region')}, "
                  f"N(z): {self.lf.name}, {len(draw_fits)} LF draws] "
                  f"({len(th)} pts, theta {th.min():.3g}-{th.max():.3g} deg, "
                  f"fit in {fit_space} w, diagonal errors):\n"
                  f"  D_ref = {D_ref:.0f} Mpc/h; break {theta_break_deg:g} deg "
                  f"-> r_b = {rb:.2f} +- {rb_err:.2f} Mpc/h\n"
                  f"  gamma_1   = {fmt(1)}\n"
                  f"  gamma_2   = {fmt(2)}\n"
                  f"  ln xi(r_b) = {fmt(0)}\n"
                  + (f"  r0 = {fit['r0']:.2f} +- {fit['r0_err']:.2f} Mpc/h "
                     f"(single power law)\n" if 'r0' in fit else '')
                  + f"  chi2/dof = {chi2:.1f}/{dof}  [{self.projection} "
                  f"projection, {self.xi_model} xi]\n"
                  f"  r range probed (central 68% of weight): "
                  f"{r_lo:.2f}-{r_hi:.1f} Mpc/h")
        return fit

    def _ensure_fit(self, panel_index, ref_bin, theta_break_deg, gamma_scale,
                    fit_kwargs=None):
        s = self._xi
        stale = (s is None or s['ref_bin'] != ref_bin
                 or s['panel'] != panel_index
                 or s['theta_break_deg'] != theta_break_deg
                 or s['gamma_scale'] != gamma_scale)
        if not stale and fit_kwargs:
            stale = any(s['opts'].get(k) != v for k, v in fit_kwargs.items()
                        if k != 'verbose')
        if stale:
            self.fit_xi_from_reference(panel_index, ref_bin, theta_break_deg,
                                       gamma_scale, **(fit_kwargs or {}))

    def _joint_draws(self, n):
        """n joint draws (k, xi params, r_break): LF draw k (None = central
        n(z)) and xi params from that draw's fit covariance."""
        s = self._xi
        f, dfs = s['fit'], s['draw_fits']
        out = []
        for i in range(n):
            if dfs:
                k, pk, ck, rbk = dfs[i % len(dfs)]
            else:
                k, pk, ck, rbk = None, f['params'], f['cov_stat'], f['r_break']
            for _ in range(20):
                p = self.rng.multivariate_normal(pk, ck)
                if p[1] > 1 and p[2] > 1:
                    break
            else:
                p = pk
            out.append((k, p, rbk))
        return out

    def _fit_summary(self):
        f = self._xi['fit']
        keys = ('r_break', 'r_break_err_nz', 'params', 'cov', 'cov_stat',
                'cov_nz', 'xi_b', 'xi_b_err', 'gamma1', 'gamma1_err',
                'gamma2', 'gamma2_err', 'err_stat', 'err_nz', 'chi2', 'dof',
                'n_points', 'fit_space', 'n_lf_draws')
        out = {k: f[k] for k in keys}
        out.update({k: f[k] for k in ('r0', 'r0_err', 'xi_model',
                                      'projection') if k in f})
        out.update(ref_bin=self._xi['ref_bin'], D_ref=self._xi['D_ref'],
                   theta_break_deg=self._xi['theta_break_deg'],
                   gamma_scale=self._xi['gamma_scale'],
                   opts=dict(self._xi['opts']))
        return out

    # -----------------------------------------------------------------
    def plot_xi_fit(self, n_mc=None, name=None, filename=None, **plot_kw):
        """Left: inferred xi(r) with 1-sigma band (fit + LF n(z) errors).
        Right: reference w(theta) and its Limber fit.
        Stored as products[name] (default 'xi_fit_p<panel>')."""
        if self._xi is None:
            raise RuntimeError("Call fit_xi_from_reference first.")
        s, fit = self._xi, self._xi['fit']
        rb, K = fit['r_break'], self._kernel(s['ref_bin'])
        draws = self._joint_draws(n_mc or max(self.n_lf_draws, 300))
        rr = np.geomspace(0.1, 200, 200)
        tg = np.geomspace(s['theta'].min() * 0.8, s['theta'].max() * 1.25, 80)
        by_bin, _ = self._bins_for_panel(s['panel'])
        name = name or f"xi_fit_p{s['panel']}"
        d = self._store(name, dict(
            kind='xi_fit', ref_bin=s['ref_bin'], panel=s['panel'],
            region=str(by_bin[s['ref_bin']]['selection'].get('region')),
            lf_name=self.lf.name, theta_break_deg=s['theta_break_deg'],
            r=rr, xi=xi_double_power_law(rr, *fit['params'], rb),
            xi_q=percentiles([xi_double_power_law(rr, *p, rbk)
                              for _, p, rbk in draws]),
            r_break=rb, r_range=s['r_range'],
            theta=s['theta'], w=s['w'], sig=s['sig'],
            theta_grid=tg, w_model=K.w_theta(tg, fit['params'], rb),
            w_q=percentiles([self._kernel(s['ref_bin'], k).w_theta(tg, p, rbk)
                             for k, p, rbk in draws]),
            fit=self._fit_summary()))
        fig, axes = draw_xi_fit(d, **plot_kw)
        self._finish(fig, name, filename)
        return fig, axes

    # -----------------------------------------------------------------
    @staticmethod
    def _bandi_shifts(Ki, Kr, g1, g2, min_dgamma=0.05, printed_sign=False):
        """(dlogtheta, dlogw) of slice kernel Ki relative to reference Kr.

        printed_sign=False: dlogw = (1 - g1) dlogtheta - L1, the form that
        collapses a self-similar power-law pair under theta*10^dlogtheta,
        w*10^dlogw. printed_sign=True: dlogw = (g1 - 1) dlogtheta - L1, as
        printed in Bandi et al. (2026) Eq. 16 and used in their limber_scale().
        (The single-slope fallback below is the same for both.)"""
        def L(g):
            return np.log10(Ki.powerlaw_amplitude(g) / Kr.powerlaw_amplitude(g))
        if abs(g2 - g1) < min_dgamma:
            gm = 0.5 * (g1 + g2)
            dth = -L(gm) / gm
            return dth, dth
        L1, L2 = L(g1), L(g2)
        dth = (L1 - L2) / (g2 - g1)
        sgn = (g1 - 1.0) if printed_sign else (1.0 - g1)
        return dth, sgn * dth - L1

    def plot_maddox_scaling_test(self, panel_index=0, ref_bin='18.5<Z<19.5',
                                 theta_break_deg=1.1, gamma_scale=1.7,
                                 n_mc=None, n_theta=60, verbose=True,
                                 fit_kwargs=None, name=None, filename=None,
                                 min_dgamma=0.05, printed_sign=False,
                                 scaling_gammas=None, **plot_kw):
        """Scale every slice to `ref_bin` with the Bandi et al. (2026)
        two-slope shifts and compare.

        gamma_scale only sets the depth used for the fixed-angle break r_b.
        scaling_gammas: (gamma_1, gamma_2) for the two-slope shifts; None
        uses the fitted xi slopes (Maddox+96 scripts: (1.7, 4)).
        Residual strips: Delta log10 w' relative to the reference
        measurement. Errors: diagonal varxi of both slices (propagated
        through the interpolation onto the reference theta grid) plus the
        sample covariance of the shifts over joint LF + xi-fit draws.
        chi2_vs_zero uses stat + Cov_k(resid); chi2_vs_model uses stat +
        Cov_k(resid - model); chi2_vs_model_stat uses stat only.

        plot_kw go to maddox_figures.draw_maddox (xlim, resid_ylim,
        nz_band_centre, show_model, ...). Stored as products[name] (default
        'maddox_p<panel>'). Returns (fig, axes, per-slice records).
        """
        by_bin, bins = self._bins_for_panel(panel_index)
        if not bins:
            print("No usable slices.")
            return None
        self._ensure_fit(panel_index, ref_bin, theta_break_deg, gamma_scale,
                         fit_kwargs)

        fit = self._xi['fit']
        rb, best = fit['r_break'], fit['params']
        g1c, g2c = float(best[1]), float(best[2])
        fixed_g = scaling_gammas is not None
        if fixed_g:
            g1c, g2c = map(float, scaling_gammas)
        r_lo, r_hi = self._xi['r_range']
        draws = self._joint_draws(n_mc or max(self.n_lf_draws, 200))
        Kref = self._kernel(ref_bin)
        Kref_k = [self._kernel(ref_bin, k) for k, _, _ in draws]
        m_ref = np.mean(_parse_bin_edges(ref_bin))
        if verbose:
            print(f"Two-slope scaling (Bandi+2026): gamma_1 = {g1c:.3f}, "
                  f"gamma_2 = {g2c:.3f}")
            if abs(g2c - g1c) < min_dgamma:
                print(f"  WARNING: |gamma_2 - gamma_1| < {min_dgamma:g}; "
                      f"falling back to the single-slope scaling.")

        data = {}
        for mb in bins:
            th_all, w_all, v_all = result_w_var(by_bin[mb])
            pos = (np.isfinite(w_all) & (w_all > 0) & np.isfinite(v_all)
                   & (v_all > 0))
            if not pos.any():
                continue
            th, w, var = th_all[pos], w_all[pos], v_all[pos]
            K = self._kernel(mb)
            Ks = [self._kernel(mb, k) for k, _, _ in draws]
            dth, dw = self._bandi_shifts(K, Kref, g1c, g2c, min_dgamma,
                                         printed_sign)
            sh_k = np.array([self._bandi_shifts(
                                 Kk, Kr, g1c if fixed_g else p[1],
                                 g2c if fixed_g else p[2],
                                 min_dgamma, printed_sign)
                             for Kk, Kr, (_, p, _) in
                             zip(Ks, Kref_k, draws)]).reshape(-1, 2)
            St, Sw = 10 ** dth, 10 ** dw
            St_k, Sw_k = 10 ** sh_k[:, 0], 10 ** sh_k[:, 1]
            tg = np.geomspace(th.min() * 0.8, th.max() * 1.25, n_theta)
            tgs = St * tg
            mod = Sw * K.w_theta(tg, best, rb)
            mc = np.array([sw * Kk.w_theta(tgs / st, p, rbk)
                           for sw, st, Kk, (_, p, rbk)
                           in zip(Sw_k, St_k, Ks, draws)])
            fo = K.frac_outside([th.min(), th.max()], r_lo, r_hi)
            data[mb] = dict(St=St, Sw=Sw, St_k=St_k, Sw_k=Sw_k, dth=dth,
                            dw=dw, sh_k=sh_k, Ks=Ks, th=th, w=w,
                            ts=St * th, ws=Sw * w, es=Sw * np.sqrt(var),
                            tg=tg, tgs=tgs, mod=mod, mc=mc, K=K,
                            var_ln=var / w ** 2, frac_outside=fo)
            if verbose:
                m = np.mean(_parse_bin_edges(mb))
                print(f"{mb:>13}: dlog theta = {dth:+.3f} +- "
                      f"{np.std(sh_k[:, 0]):.3f}, dlog w = {dw:+.3f} +- "
                      f"{np.std(sh_k[:, 1]):.3f} (Euclidean 0.2 dm = "
                      f"{0.2 * (m - m_ref):+.3f}); Limber weight outside "
                      f"reference-constrained r: {100*fo[0]:.0f}% / "
                      f"{100*fo[1]:.0f}% at theta_min / theta_max")
        if ref_bin not in data:
            raise ValueError("Reference slice has no positive w.")
        ref = data[ref_bin]
        lref_t, lref_w = np.log(ref['ts']), np.log(ref['ws'])

        out, slices = [], []
        for mb, d in data.items():
            rec = {'mag_bin': mb, 'D_ratio': d['St'],
                   'D_ratio_err': float(np.std(d['St_k'])),
                   'w_ratio': d['Sw'], 'w_ratio_err': float(np.std(d['Sw_k'])),
                   'dlog_theta': d['dth'],
                   'dlog_theta_err': float(np.std(d['sh_k'][:, 0])),
                   'dlog_w': d['dw'],
                   'dlog_w_err': float(np.std(d['sh_k'][:, 1])),
                   'theta': d['th'], 'theta_scaled': d['ts'],
                   'w_scaled': d['ws'], 'w_scaled_err': d['es']}
            strip = None
            if mb != ref_bin:
                th, St, St_k = d['th'], d['St'], d['St_k']
                Slo, Shi = min(St, St_k.min()), max(St, St_k.max())
                ins = ((np.log(Slo * th) >= lref_t[0])
                       & (np.log(Shi * th) <= lref_t[-1]))
                if ins.sum() >= 2:
                    ii = np.flatnonzero(ins)
                    thi, wi = th[ii], d['w'][ii]

                    def resid(st, sw):
                        M = _interp_matrix(np.log(st * thi), lref_t)
                        return (np.log(sw * wi) - M @ lref_w) / _LN10, M

                    res, M = resid(St, d['Sw'])
                    # diagonal data errors of this slice and of the reference
                    # (the interpolation correlates neighbouring residuals)
                    Cres = (np.diag(d['var_ln'][ii])
                            + (M * ref['var_ln']) @ M.T) / _LN10 ** 2
                    res_k = np.array([resid(st, sw)[0] for st, sw
                                      in zip(St_k, d['Sw_k'])])
                    mo = np.log10(d['Sw'] * d['K'].w_theta(thi, best, rb)
                                  / Kref.w_theta(St * thi, best, rb))
                    mo_k = np.array([
                        np.log10(sw * Kk.w_theta(thi, p, rbk)
                                 / Kr.w_theta(st * thi, p, rbk))
                        for sw, st, Kk, Kr, (_, p, rbk)
                        in zip(d['Sw_k'], St_k, d['Ks'], Kref_k, draws)])
                    C0 = Cres + _sample_cov(res_k)
                    Cm = Cres + _sample_cov(res_k - mo_k)
                    g = d['tgs']
                    ref_mc = np.array([Kr.w_theta(g, p, rbk)
                                       for Kr, (_, p, rbk)
                                       in zip(Kref_k, draws)])
                    mean, mean_err = _gls_mean(res, C0)
                    strip = dict(
                        theta_scaled=St * thi, resid=res,
                        resid_err=np.sqrt(np.diag(Cres)),
                        resid_err_tot=np.sqrt(np.diag(C0)),
                        resid_err_model=np.sqrt(np.diag(Cm)),
                        model_offset=mo, offset_grid=g,
                        offset_model=np.log10(d['mod']
                                              / Kref.w_theta(g, best, rb)),
                        offset_q=percentiles(np.log10(d['mc'] / ref_mc)),
                        n=int(ins.sum()),
                        chi2_vs_zero=_chi2(res, C0),
                        chi2_vs_model=_chi2(res - mo, Cm),
                        chi2_vs_model_stat=_chi2(res - mo, Cres),
                        mean_resid=mean, mean_resid_err=mean_err)
                    rec.update({k: v for k, v in strip.items()
                                if k not in ('theta_scaled', 'offset_grid',
                                             'offset_model', 'offset_q')})
                    if verbose:
                        print(f"{mb:>13}: n={strip['n']}, "
                              f"<dlog w'> = {mean:+.3f} +- {mean_err:.3f}, "
                              f"chi2 vs 0 = {strip['chi2_vs_zero']:.1f}, "
                              f"chi2 vs model = {strip['chi2_vs_model']:.1f} "
                              f"(stat only {strip['chi2_vs_model_stat']:.1f})")
            out.append(rec)
            slices.append(dict(
                label=mb, is_ref=(mb == ref_bin),
                D_ratio=d['St'], D_ratio_err=float(np.std(d['St_k'])),
                D_ratio_draws=d['St_k'],
                w_ratio=d['Sw'], w_ratio_err=float(np.std(d['Sw_k'])),
                w_ratio_draws=d['Sw_k'],
                dlog_theta=d['dth'],
                dlog_theta_err=float(np.std(d['sh_k'][:, 0])),
                dlog_theta_draws=d['sh_k'][:, 0],
                dlog_w=d['dw'], dlog_w_err=float(np.std(d['sh_k'][:, 1])),
                dlog_w_draws=d['sh_k'][:, 1],
                theta=d['th'], w=d['w'],
                theta_scaled=d['ts'], w_scaled=d['ws'],
                w_scaled_err=d['es'], theta_grid=d['tg'],
                theta_grid_scaled=d['tgs'], w_model=d['mod'],
                w_q=percentiles(d['mc']), frac_outside=d['frac_outside'],
                strip=strip))

        regions = sorted({str(by_bin[b]['selection'].get('region'))
                          for b in data})
        name = name or f"maddox_p{panel_index}"
        prod = self._store(name, dict(
            kind='maddox', panel=panel_index, ref_bin=ref_bin,
            regions=regions, gamma_scale=gamma_scale,
            theta_break_deg=theta_break_deg, lf_name=self.lf.name,
            scaling='Bandi+2026 two-slope', printed_sign=printed_sign,
            scaling_gamma1=g1c, scaling_gamma2=g2c, min_dgamma=min_dgamma,
            fit=self._fit_summary(), slices=slices, n_draws=len(draws)))
        fig, axes = draw_maddox(prod, self.colours, **plot_kw)
        self._finish(fig, name, filename)
        self.maddox_results = out
        return fig, axes, out

    # -----------------------------------------------------------------
    def fit_eta(self, *args, eta_range=(-2.0, 6.0), eta_fid=0.0, **kw):
        """fit_evolution(model='eta') (shape fixed in comoving coords)."""
        return self.fit_evolution(*args, model='eta', value_range=eta_range,
                                  value_fid=eta_fid, **kw)

    def fit_evolution(self, panel_index=0, ref_bin='18.5<Z<19.5',
                      theta_break_deg=1.1, gamma_scale=1.7, z_ref=None,
                      model='eps', value_range=(-3.0, 5.0), n_grid=33,
                      slices=None, theta_min=None, theta_max=None,
                      fit_kwargs=None, n_draws_cov=100, n_iter=2,
                      value_fid=0.0, apply_best=False, name=None,
                      filename=None, verbose=True, **plot_kw):
        """Chi^2 minimisation for the clustering-evolution parameter.

        model='eps' (default): xi shape fixed in proper coordinates,
            xi(r_c, z) = s^-(3+eps) xi_ref(r_c/s), s = (1+z)/(1+z_ref)
            (Maddox+1996 eqn 35a: each slope gamma evolves as
            s^(gamma-3-eps)).
        model='eta': shape fixed in comoving coordinates,
            xi(r_c, z) = s^-eta xi_ref(r_c).

        For each value the reference xi(r) is refitted (fit_kwargs as in
        fit_xi_from_reference), and every other slice's w(theta) is compared
        with its Limber prediction using diag(varxi) + C_model, where C_model
        (LF n(z) + xi-fit errors from n_draws_cov joint draws) is computed at
        a fiducial value and held fixed during the scan. After each scan the
        fiducial moves to the best fit (n_iter scans in total).

        slices      : which slices enter chi^2 (default all but the ref).
        theta_min/max: theta range for those slices [deg].
        z_ref       : pivot (default: median z of the reference n(z)).
        apply_best  : leave the best-fit evolution set on the object
                      (otherwise the previous evolution is restored).

        Returns a dict: model, value, err_lo, err_hi (Delta chi^2 = 1),
        chi2_min, dof, the scan (grid, chi2_grid) and per-slice chi^2.
        """
        if model not in EVOLUTION_MODELS:
            raise ValueError(f"model must be one of {list(EVOLUTION_MODELS)}")
        make_evo = EVOLUTION_MODELS[model]
        eta_range, eta_fid = value_range, value_fid
        fit_kwargs = dict(fit_kwargs or {})
        fit_kwargs['verbose'] = False
        fit_kwargs.pop('n_draws', None)
        by_bin, bins = self._bins_for_panel(panel_index)
        if ref_bin not in by_bin:
            raise ValueError(f"ref_bin '{ref_bin}' not in {bins}")
        if z_ref is None:
            z_ref = self._nz(ref_bin)['zmed']
        test = [b for b in bins if b != ref_bin
                and (slices is None or b in slices)]

        sdat = {}
        for mb in test:
            th, w, var = result_w_var(by_bin[mb])
            keep = np.isfinite(w) & np.isfinite(var) & (var > 0)
            if theta_min is not None:
                keep &= th >= theta_min
            if theta_max is not None:
                keep &= th <= theta_max
            if keep.sum() < 2:
                continue
            sdat[mb] = dict(th=th[keep], w=w[keep], var=var[keep])
        test = list(sdat)
        if not test:
            raise ValueError("No slices besides the reference to fit.")
        n_points = {mb: len(d['w']) for mb, d in sdat.items()}

        old_evo = self.evolution
        args = (panel_index, ref_bin, theta_break_deg, gamma_scale)

        def set_eta(eta):
            self.set_evolution(make_evo(eta, z_ref))

        def total_cov(eta):
            """diag(varxi) + model covariance at this eta, per slice."""
            set_eta(eta)
            self.fit_xi_from_reference(*args, n_draws=n_draws_cov,
                                       **fit_kwargs)
            draws = self._joint_draws(n_draws_cov)
            return {mb: np.diag(d['var']) + _sample_cov(np.array(
                [self._kernel(mb, k).w_theta(d['th'], p, rb)
                 for k, p, rb in draws])) for mb, d in sdat.items()}

        def chi2_parts(eta, Cs):
            set_eta(eta)
            f = self.fit_xi_from_reference(*args, n_draws=0, **fit_kwargs)
            return {mb: _chi2(self._kernel(mb).w_theta(
                        d['th'], f['params'], f['r_break']) - d['w'], Cs[mb])
                    for mb, d in sdat.items()}

        etas = np.linspace(*eta_range, n_grid)
        dof = sum(n_points.values()) - 1
        history = []
        try:
            for it in range(max(1, n_iter)):
                Cs = total_cov(eta_fid)
                tot = lambda e: sum(chi2_parts(e, Cs).values())
                parts = [chi2_parts(e, Cs) for e in etas]
                grid = np.array([sum(p.values()) for p in parts])
                i = int(np.argmin(grid))
                lo_b, hi_b = etas[max(i - 1, 0)], etas[min(i + 1, n_grid - 1)]
                if lo_b < hi_b:
                    sol = minimize_scalar(tot, bounds=(lo_b, hi_b),
                                          method='bounded',
                                          options={'xatol': 1e-4})
                    eta_best, chi2_min = float(sol.x), float(sol.fun)
                else:
                    eta_best, chi2_min = float(etas[i]), float(grid[i])

                def crossing(edge):
                    g = lambda e: tot(e) - chi2_min - 1.0
                    if g(edge) <= 0:
                        return None
                    return brentq(g, *sorted((eta_best, edge)), xtol=1e-4)
                e_hi, e_lo = crossing(etas[-1]), crossing(etas[0])
                err_hi = None if e_hi is None else e_hi - eta_best
                err_lo = None if e_lo is None else eta_best - e_lo
                best_parts = chi2_parts(eta_best, Cs)
                history.append(dict(iter=it, eta_fid=eta_fid, eta=eta_best,
                                    chi2_min=chi2_min, err_lo=err_lo,
                                    err_hi=err_hi))
                if verbose:
                    fe = lambda e: 'beyond range' if e is None else f"{e:.3f}"
                    print(f"{model} fit, iteration {it + 1} (model cov at "
                          f"{model}_fid = {eta_fid:.3f}): {model} = "
                          f"{eta_best:.3f} "
                          f"-{fe(err_lo)} +{fe(err_hi)}, chi2/dof = "
                          f"{chi2_min:.1f}/{dof}")
                eta_fid = eta_best
        finally:
            if not apply_best:
                self.set_evolution(old_evo)
        if apply_best:
            set_eta(eta_best)

        result = dict(kind='evolution', model=model, panel=panel_index,
                      ref_bin=ref_bin, lf_name=self.lf.name,
                      value=eta_best, err_lo=err_lo, err_hi=err_hi,
                      chi2_min=chi2_min, dof=dof,
                      z_ref=z_ref, grid=etas, chi2_grid=grid,
                      chi2_grid_parts={mb: np.array([p[mb] for p in parts])
                                       for mb in test},
                      chi2_parts_at_min=best_parts, n_points=n_points,
                      slices=test, all_slices=list(bins), history=history,
                      settings=dict(theta_break_deg=theta_break_deg,
                                    gamma_scale=gamma_scale,
                                    theta_min=theta_min, theta_max=theta_max,
                                    n_draws_cov=n_draws_cov, n_iter=n_iter,
                                    fit_kwargs={k: v for k, v in
                                                fit_kwargs.items()
                                                if k != 'verbose'}),
                      evolution=make_evo(eta_best, z_ref).label)
        if verbose:
            for mb in test:
                print(f"   {mb:>13}: chi2 = {best_parts[mb]:.1f} "
                      f"({n_points[mb]} points)")
            print(f"  pivot z_ref = {z_ref:.3f}")

        name = name or f"{model}_p{panel_index}"
        result = self._store(name, result)
        fig, _ = draw_eta(result, self.colours, **plot_kw)
        self._finish(fig, name, filename)
        self.evolution_result = result
        return result


# ---------------------------------------------------------------------------
# Example run (edit paths / selections to suit)
# ---------------------------------------------------------------------------
def run(clustering_results, plot_dir, tag='WWC', region='WWC',
        ref_bin='18.5<Z<19.5', **kw):
    """Fit, scale, fit eps, and write every figure, table and the pickle."""
    acp = AngularClusteringPlots(clustering_results, plot_dir=plot_dir, **kw)
    acp.assign_results_to_panel(0, {'region': region})
    acp.plot_nz(name='nz')
    acp.fit_xi_from_reference(ref_bin=ref_bin)
    acp.plot_xi_fit(name=f'xi_fit_{tag}')
    acp.plot_maddox_scaling_test(ref_bin=ref_bin, name=f'maddox_{tag}')
    acp.fit_evolution(ref_bin=ref_bin, name=f'eps_{tag}')
    acp.write_tables(maddox=f'maddox_{tag}', eta=f'eps_{tag}')
    acp.save_products('maddox_results.pkl')
    return acp
from common.paths import DATA_DIR, topic_paths  # noqa: E402
PLOT_DIR, RESULTS_DIR, plot_path, results_path = topic_paths('angular_clustering')

RUN_NAME = '202620307_magslices_total_mask++_final_yesmask_det16'


# Analysis methods (both use the LF n(z) and the corrected dlogw sign):
#   repo     : Limber projection, double-power-law xi, two-slope scaling at
#              the fitted slopes.
#   maddox96 : as the Maddox+96 scripts (limber_scale / w_lum_Nz_fit): exact
#              (non-Limber) projection, single power-law xi, scaling shifts
#              from Limber amplitudes at gamma = 1.7 and 4.
METHODS = {
    'repo': dict(projection='limber', xi_model='double', scaling_gammas=None),
    'maddox96': dict(projection='exact', xi_model='power_law',
                     scaling_gammas=(1.7, 4.0)),
}


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Maddox-style Limber scaling '
                                 'test of the WAVES w(theta).')
    ap.add_argument('--method', choices=sorted(METHODS), default='repo',
                    help='repo (default) or maddox96; maddox96 outputs go '
                         'to plots/angular_clustering/maddox96/')
    ap.add_argument('--evolution', choices=sorted(EVOLUTION_MODELS),
                    default='eps', help='evolution model to fit')
    args = ap.parse_args()
    method = METHODS[args.method]

    # w(theta) run to analyse: $WAVES_AC_RUN, else $WAVES_DATA/waves_ac/<RUN_NAME>
    # (on the cluster: /mnt/astro-xcs/shared/sp624_backup/angular_clustering_waves/)
    results_dir = os.environ.get('WAVES_AC_RUN',
                                 str(DATA_DIR / 'waves_ac' / RUN_NAME))
    out_dir = PLOT_DIR if args.method == 'repo' else PLOT_DIR / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = str(out_dir)

    all_results = []
    for fname in os.listdir(results_dir):
        if fname.endswith('.json'):
            with open(os.path.join(results_dir, fname)) as f:
                all_results.append(json.load(f))

    lf = aasdh_gama_lf()

    plots = AngularClusteringPlots(
        all_results,
        num_panels=3,
        lf=lf,
        include_nz_errors=True,
        n_lf_draws=200,
        kcorr=0.0,
        evolution=None,
        band_alpha=0.3,
        plot_dir=plot_dir,        # NEW: every figure/table/pickle goes here
        use_tex=True,             # falls back to mathtext if latex is missing
        projection=method['projection'],
        xi_model=method['xi_model'],
    )

    # --- Combine north + south --------------------------------------------------
    plots.combine_regions(('WWN', 'WWS'), weights='inverse_variance')

    common = {
        'survey_depth':       ['16<Z<17.5', '17.5<Z<18.5', '18.5<Z<19.5',
                               '19.5<Z<20.5', '20.5<Z<21.25'],
        'star_gal_method':    ['TOPZ/SFM/R50'],
        'target_selection':   ['galaxy'],
        'ghostmask_selection':['with ghostmask'],
    }
    plots.assign_results_to_panel(0, {**common, 'region': ['WWN+WWS']})
    plots.assign_results_to_panel(1, {**common, 'region': ['WWN']})
    plots.assign_results_to_panel(2, {**common, 'region': ['WWS']})

    fit_kwargs = {'fit_space': 'linear'}      # 'cov_mode' removed; e.g. add 'theta_max': 3

    plots.plot_nz(0, name='nz')               # -> plot_dir/nz.pdf

    # --- chi^2 minimisation for the evolution (Maddox+96 eps model) --------------
    # model='eta' instead keeps the shape of xi fixed in comoving coordinates
    evo_fit = plots.fit_evolution(
        0, ref_bin='18.5<Z<19.5', fit_kwargs=fit_kwargs,
        model=args.evolution,
        value_range=(-3, 5) if args.evolution == 'eps' else (-2, 6),
        n_grid=33, theta_min=None, theta_max=None, slices=None,
        name=f'{args.evolution}_WWC')         # -> plot_dir/eps_WWC.pdf

    # use the best-fit evolution for the scaling plots
    plots.set_evolution(EVOLUTION_MODELS[evo_fit['model']](
        evo_fit['value'], evo_fit['z_ref']))

    for panel, tag in [(0, 'WWC')]:
        plots.plot_maddox_scaling_test(
            panel, ref_bin='18.5<Z<19.5', fit_kwargs=fit_kwargs,
            name=f'maddox_{tag}',             # -> plot_dir/maddox_WWC.pdf
            xlim=(3e-3, 10), resid_ylim=(-0.3, 0.3),
            nz_band_centre='model', show_model=True,   # printed_sign=True to compare
            scaling_gammas=method['scaling_gammas'])
        plots.plot_xi_fit(name=f'xi_fit_{tag}')        # -> plot_dir/xi_fit_WWC.pdf

    # --- tables and saved results ------------------------------------------------
    plots.write_tables(maddox='maddox_WWC', eta=f'{args.evolution}_WWC')   # -> maddox_tables.tex
    plots.save_products('maddox_results.pkl')                # -> plot_dir/maddox_results.pkl
