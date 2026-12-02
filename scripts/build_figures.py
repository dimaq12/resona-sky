"""Reproduce all 5 publication vector figures (paper/figs/fig1..fig5.pdf) from cached data/.

White background, vector PDF, TrueType (Type 42) fonts, Okabe-Ito colours.  Only pixel sky/image
layers are rasterised (300 dpi).  Every number drawn here is read from the cached results in
forensic/*.json and forensic_atlas/*.npz|npy; nothing is re-simulated except the 300-tile white-noise
reference of Fig. 1a (same estimator as forensic/h5_clean.py, seed 11).

    python3 scripts/build_figures.py
"""
import csv, json, os, sys, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
from PIL import Image

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FD = str(ROOT / 'data' / 'json')
AT = str(ROOT / 'data' / 'arrays')
CAT = str(ROOT / 'data' / 'catalogs')
OUT = str(ROOT / 'paper' / 'figs')
os.makedirs(OUT, exist_ok=True)
J = lambda n: json.load(open(f'{FD}/{n}'))

# Okabe-Ito
K, ORG, SKY, GRN, YEL, BLU, VER, PUR = '#000000', '#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7'
GREY = '#8c8c8c'
plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300, 'figure.dpi': 100,
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 6.8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'legend.frameon': False, 'axes.titlepad': 4,
})
FULL, COL = 7.1, 3.4


def tag(ax, s, x=0.02, y=0.97, color=K):
    ax.text(x, y, s, transform=ax.transAxes, ha='left', va='top', fontsize=9, fontweight='bold', color=color)


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf')
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 1
def white_noise_reads(n=300):
    if os.path.isdir('/home/dima/mathexperements/resona'): sys.path.insert(0, '/home/dima/mathexperements/resona')
    from resona import cost, free
    hann = np.outer(np.hanning(10)[1:-1], np.hanning(10)[1:-1])
    rng = np.random.default_rng(11); res = []
    for _ in range(n):
        T = rng.normal(size=(64, 64))
        X = np.lib.stride_tricks.sliding_window_view(T, (8, 8))[::4, ::4].reshape(-1, 8, 8)
        X = ((X - X.mean((1, 2), keepdims=True)) * hann).reshape(-1, 64)
        ev = np.clip(np.linalg.eigvalsh(X.T @ X / len(X)), 0, None); q = 64 / len(X)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); xi = free.rie_clean(ev, q)
        edge = np.median(ev) * (1 + np.sqrt(q)) ** 2
        res.append([ev.sum() ** 2 / (ev ** 2).sum(), xi[ev > edge].sum() / max(xi[ev <= edge].sum(), 1e-300),
                    cost.weyl_exponent(np.sort(ev)[np.sort(ev) > 0], k=2.0)[0]])
    return np.array(res)


def fig1():
    h5 = np.load(f'{AT}/h5_results.npz')
    wn = white_noise_reads()
    ph = np.concatenate([h5[f'phone {k}'] for k in ('232136', '232140', '232144')])
    rows = [('White\nnoise', wn), ('Phone\nsky', ph), ('SMACS\nF090W', h5['JWST SMACS F090W']),
            ('HUDF\nF160W', h5['HST WFC3 F160W']), ('Cliffs\nF770W', h5['JWST MIRI Cosmic Cliffs'])]
    g = J('iso_geometry.json')
    fig = plt.figure(figsize=(FULL, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 0.85], wspace=0.62, left=0.065, right=0.985, bottom=0.22, top=0.9)
    # (a) participation ratio + spike/bulk
    a = fig.add_subplot(gs[0])
    pos = np.arange(len(rows))
    bp = a.boxplot([r[1][:, 0] for r in rows], positions=pos, widths=0.5, showfliers=False, patch_artist=True,
                   medianprops=dict(color=K, lw=1.0), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for p, c in zip(bp['boxes'], [GREY, SKY, BLU, GRN, VER]):
        p.set(facecolor=c, alpha=0.55, lw=0.6)
    for i, (_, r) in enumerate(rows):
        a.text(i - 0.3, np.median(r[:, 0]), f'{np.median(r[:, 0]):.1f}', ha='right', va='center', fontsize=6.4)
    a.set_yscale('log'); a.set_ylim(1, 40); a.set_ylabel(r'Patch participation ratio $\Phi_1$')
    a.set_xticks(pos); a.set_xticklabels([r[0] for r in rows], fontsize=6.6); a.set_xlim(-0.8, 4.6)
    a2 = a.twinx(); a2.plot(pos, [np.median(r[1][:, 1]) for r in rows], 'D-', color=ORG, ms=3.5, lw=0.9)
    a2.set_yscale('log'); a2.set_ylim(3, 1e4); a2.set_ylabel('RIE spike / bulk energy', color=ORG)
    a2.tick_params(axis='y', colors=ORG, which='both')
    for i, (_, r) in enumerate(rows):
        v = np.median(r[:, 1]); a2.text(i + 0.12 if i < 4 else i - 0.15, v * 0.55 if i < 4 else v * 1.5, ha='left' if i < 4 else 'right', s= f'{v:.0f}' + r'$\times$' if v > 20 else f'{v:.1f}' + r'$\times$',
                                        color=ORG, fontsize=6.2)
    a.set_title(r'(a) Calibration ladder, 64$\times$64 tiles ($n$ = 300 each)')
    # (b) azimuthal harmonics around the brightest star
    b = fig.add_subplot(gs[1])
    m = np.arange(1, 13)
    hj = np.array(g['smacs']['snow_logE']['harm']); hh = np.array(g['hst']['snow_logE']['harm'])
    b.bar(m - 0.2, hj, 0.4, color=BLU, label='JWST NIRCam (SMACS star)')
    b.bar(m + 0.2, hh, 0.4, color=VER, label='HST WFC3 (HUDF star)')
    b.annotate(f'$m=6$: {hj[5]:.2f}', (6 - 0.2, hj[5]), (7.3, 0.47), fontsize=6.8, color=BLU,
               arrowprops=dict(arrowstyle='-', lw=0.5, color=BLU))
    b.annotate(f'$m=4$: {hh[3]:.2f}', (4 + 0.2, hh[3]), (1.0, 0.34), fontsize=6.8, color=VER,
               arrowprops=dict(arrowstyle='-', lw=0.5, color=VER))
    b.set_xticks(m); b.set_xlabel('Azimuthal harmonic $m$'); b.set_ylabel(r'Power fraction of $\log E_{\rm iso}(\theta)$')
    b.set_ylim(0, 0.62); b.legend(loc='upper left', fontsize=6.2)
    b.set_title('(b) Diffraction-spike symmetry')
    # (c) axis-aligned border share
    c = fig.add_subplot(gs[2])
    fr = [('SMACS', g['smacs']), ('HUDF', g['hst']), ('Cliffs', g['cc'])]
    x = np.arange(3)
    c.bar(x - 0.19, [f[1]['axis_share_tile'] for f in fr], 0.38, color=GREY, label=r'64$\times$64 tile scan')
    c.bar(x + 0.19, [f[1]['axis_share_iso'] for f in fr], 0.38, color=GRN, label=r'tile-free $\Phi_{\rm iso}$')
    for i, f in enumerate(fr):
        c.text(i - 0.19, f[1]['axis_share_tile'] + 0.012, f"{f[1]['axis_share_tile']:.3f}", ha='center', fontsize=6, rotation=90, va='bottom')
        c.text(i + 0.19, f[1]['axis_share_iso'] + 0.012, f"{f[1]['axis_share_iso']:.3f}", ha='center', fontsize=6, rotation=90, va='bottom')
    c.axhline(20 / 90, color=K, ls='--', lw=0.7, label='isotropic reference 0.222')
    c.set_xticks(x); c.set_xticklabels([f[0] for f in fr]); c.set_ylim(0, 1.12)
    c.set_ylabel(r'Border share within $\pm10^\circ$ of $x$/$y$ axes'); c.legend(loc='upper right', fontsize=6.2)
    c.set_title('(c) Square-halo artefact')
    save(fig, 'fig1_invariance_ladder')


# ---------------------------------------------------------------- Fig. 2
def fig2():
    W = J('spec27_smacs_wl_20.json'); D = J('spec26_dark_regions.json'); A = J('spec26_arcs.json')
    d = np.load(f'{AT}/spec27_ks_20.npz')
    base = np.asarray(Image.open(f'{AT}/spec27_mosaic_f200w.jpg').convert('L'), float) / 255.0
    sc = 8.0; H, Wd = base.shape; pix = 0.031 * sc / 60.0   # arcmin per preview pixel
    fig = plt.figure(figsize=(FULL, 4.35))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.72, 1.05], hspace=0.28, left=0.085, right=0.985, bottom=0.1, top=0.955)
    top = gs[0].subgridspec(1, 2, wspace=0.06); bot = gs[1].subgridspec(1, 3, wspace=0.42, width_ratios=[1.15, 1.0, 1.0])
    E, B, cov, cell = d['snrE'], d['snrB'], d['cov'], float(d['cell'])
    yy = (np.arange(E.shape[0]) + .5) * cell / sc; xx = (np.arange(E.shape[1]) + .5) * cell / sc
    bx, by = float(d['bx']) / sc, float(d['by']) / sc
    ks = W['ks']
    for k, (M, ttl) in enumerate(((E, rf"(a) $\kappa_E$ S/N, 20$''$ smoothing (peak {ks['snrE_global_max']:.1f}, BCG {ks['snrE_at_bcg']:.1f})"),
                                  (B, rf"(b) $\kappa_B$ curl control (rms {ks['snrB_rms']:.2f}, max $|\kappa_B|$ {ks['snrB_absmax']:.1f})"))):
        a = fig.add_subplot(top[k])
        a.imshow(base, cmap='Greys', vmin=0.02, vmax=0.9, extent=(0, Wd, H, 0), rasterized=True, interpolation='antialiased')
        Mm = np.where(cov, M, np.nan)
        a.contour(xx, yy, Mm, levels=[2, 4, 6, 8, 10], colors=[BLU], linewidths=[0.5, 0.7, 0.9, 1.1, 1.3])
        a.contour(xx, yy, Mm, levels=[-4, -2], colors=[VER], linewidths=[0.9, 0.6], linestyles='dashed')
        a.plot(bx, by, '+', color=ORG, ms=9, mew=1.6)
        a.set_xlim(0, Wd); a.set_ylim(H, 0); a.set_xticks([]); a.set_yticks([])
        a.plot([Wd * 0.04, Wd * 0.04 + 1 / pix], [H * 0.93] * 2, color=K, lw=1.5); a.text(Wd * 0.04, H * 0.88, "1'", fontsize=7)
        a.set_title(ttl, fontsize=7.8)
    # (c) shear profile
    c = fig.add_subplot(bot[0]); P = W['profile']; r = np.array([0.5 * (p['r_lo'] + p['r_hi']) for p in P])
    c.errorbar(r, [p['gt'] for p in P], yerr=[p['err'] for p in P], fmt='o-', ms=3, lw=0.9, capsize=2, color=BLU,
               label=rf"$\gamma_t$  (S/N = {W['profile_summary']['combined_snr_t']:.2f}; $\chi^2$ = {W['profile_summary']['chi2_t']:.1f}/9)")
    c.errorbar(r * 1.03, [p['gx'] for p in P], yerr=[p['err'] for p in P], fmt='s--', ms=2.5, lw=0.7, capsize=2, color=GREY,
               label=rf"$\gamma_\times$  ($\chi^2$ = {W['profile_summary']['chi2_x']:.2f}/9)")
    c.axhline(0, color=K, lw=0.5); c.set_xscale('log'); c.set_xlim(10, 230)
    c.set_xlabel('Radius from BCG [arcsec]'); c.set_ylabel('Reduced shear'); c.set_ylim(-0.05, 0.135); c.legend(loc='upper left', fontsize=6.0)
    c.set_title(f"(c) {W['catalogue']['n_background']:,} background galaxies")
    # (d) ICL: well vs outskirts in equal-brightness bands (unfiltered)
    e = fig.add_subplot(bot[1])
    bands = list(D['F200W']['без фильтра'].keys()); lab = [r'$-1$–0.5$\sigma$', r'0.5–1.5$\sigma$', r'1.5–3$\sigma$']
    for f, col, off in (('F090W', SKY, -0.13), ('F200W', BLU, 0.13)):
        R = D[f]['без фильтра']
        w = [R[b]['aniso_a']['well'] for b in bands]; o = [R[b]['aniso_a']['outer'] for b in bands]
        for i in range(3):
            e.plot([i + off, i + off], [w[i], o[i]], color=col, lw=0.8)
        e.plot(np.arange(3) + off, w, 'o', color=col, ms=4, label=f'{f} cluster well')
        e.plot(np.arange(3) + off, o, 'o', mfc='white', mec=col, ms=4, label=f'{f} outskirts')
        for i, b in enumerate(bands):
            pv = R[b]['aniso_a']['p_blocks']; ex = int(np.floor(np.log10(pv)))
            s = f'{pv / 10 ** ex:.1f}e{ex}' if pv < 1e-3 else f'{pv:.2f}'
            e.text(i + off, max(w[i], o[i]) + 0.012, s.replace('e', r'$\times10^{') + ('}$' if 'e' in s else ''), ha='center',
                   fontsize=5.6, color=col, rotation=90, va='bottom')
    e.set_xticks(range(3)); e.set_xticklabels(lab, fontsize=6.6); e.set_xlim(-0.5, 2.5); e.set_ylim(0.2, 0.86)
    e.set_ylabel('Gradient anisotropy $a$'); e.set_xlabel('Pixel brightness band')
    e.legend(loc='upper left', fontsize=5.8, ncol=1); e.set_title('(d) Diffuse light, well vs outskirts')
    # (e) catalogue multiple images: tangential vs cross ellipticity
    g = fig.add_subplot(bot[2])
    rows = [('F090W', 'BCG'), ('F090W', 'центр дуг'), ('F200W', 'BCG'), ('F200W', 'центр дуг')]
    lab2 = ['F090W\nBCG', 'F090W\narc ctr', 'F200W\nBCG', 'F200W\narc ctr']
    for i, (f, cn) in enumerate(rows):
        R = A[f][cn]
        g.bar(i - 0.18, R['gt'], 0.34, color=BLU); g.bar(i + 0.18, R['gx'], 0.34, color=GREY)
        g.text(i, 0.034, f"$p$={R['p']:.2f}", ha='center', fontsize=6)
    from matplotlib.patches import Patch
    hd = [Patch(color=BLU, label=r'$\langle e_t\rangle$'), Patch(color=GREY, label=r'$\langle e_\times\rangle$')]
    g.axhline(0, color=K, lw=0.5); g.set_ylim(-0.045, 0.045); g.set_xticks(range(4)); g.set_xticklabels(lab2, fontsize=6.2)
    g.set_ylabel('Mean ellipticity component'); g.legend(handles=hd, loc='lower left', fontsize=6.2, ncol=2)
    g.set_title(f"(e) {A['F090W']['BCG']['n']} catalogued multiple images")
    save(fig, 'fig2_smacs_lensing_icl')


# ---------------------------------------------------------------- Fig. 3
def fig3():
    C = J('spec27_cmb_audit.json')['A1']
    cs = np.load(f'{AT}/spec25_coldspot_planck.npz'); T, P = cs['T'] * 1e6, cs['P']
    S2, S1 = np.array(C['set2_points']), np.array(C['set1_points'])
    m, n = S2[:, 3], S2[:, 4]; rho = np.corrcoef(m, n)[0, 1]
    zm = lambda x: (x - m.mean()) / m.std(ddof=1); zn = lambda x: (x - n.mean()) / n.std(ddof=1)
    Jz = (zm(m) + zn(n)) / np.sqrt(2 + 2 * rho)
    cols = {'SMICA': ORG, 'NILC': GRN, 'Commander': BLU}; mk = {'SMICA': '*', 'NILC': 'P', 'Commander': 'X'}
    fig = plt.figure(figsize=(FULL, 4.9))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.55, left=0.065, right=0.985, bottom=0.085, top=0.955)
    ext = (20, -20, -20, 20)
    for k, (M, cm, lab, ttl, vr) in enumerate(((T, 'RdBu_r', r'$\Delta T$ [$\mu$K]', r'(a) SMICA $\Delta T$, 40$^\circ\times$40$^\circ$', (-250, 250)),
                                              (P, 'viridis', r'$\Phi_{\rm iso}$', r'(b) Jet effective rank $\Phi_{\rm iso}$', (None, None)))):
        a = fig.add_subplot(gs[0, k])
        im = a.imshow(M, cmap=cm, vmin=vr[0], vmax=vr[1], extent=ext, rasterized=True, origin='upper')
        a.add_patch(plt.Circle((0, 0), 5, fill=False, ec=K if k else K, lw=0.8, ls='--'))
        a.set_xlabel(r'$\Delta l$ [deg]'); a.set_ylabel(r'$\Delta b$ [deg]') if k == 0 else None
        cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03); cb.set_label(lab, fontsize=7); cb.ax.tick_params(labelsize=6)
        a.set_title(ttl)
    c = fig.add_subplot(gs[0, 2])
    c.scatter(m, n, s=2.5, c=GREY, alpha=0.6, lw=0, rasterized=True, label=f'{len(S2):,} depth-matched troughs')
    for k, col in cols.items():
        R = C['real'][k]; c.scatter(R['mp_rank_X'], R['nonradial_frac'], s=60 if k == 'SMICA' else 30, marker=mk[k], c=col,
                                    edgecolors=K, lw=0.4, zorder=5, label=k)
    c.set_xlabel(r'mp\_rank$_X$ (patch spectral rank)'.replace(r'mp\_rank$_X$', r'$\mathrm{mp\_rank}_X$'))
    c.set_ylim(0.40, 0.97); c.set_ylabel('Non-radial energy fraction'); c.legend(loc='lower right', fontsize=6, markerscale=0.9, handletextpad=0.2)
    c.set_title(rf'(c) Set 2: rank vs. shape ($\rho$ = {rho:+.3f})')
    h = fig.add_subplot(gs[1, 0])
    h.hist(Jz, bins=60, color=GREY, alpha=0.8)
    for i, (k, col) in enumerate(cols.items()):
        R = C['real'][k]; jr = (zm(R['mp_rank_X']) + zn(R['nonradial_frac'])) / np.sqrt(2 + 2 * rho)
        h.axvline(jr, color=col, lw=1.0, ls=['-', '--', ':'][i]); h.text(jr - 0.15, 88 - 13 * i, f'{k} {jr:.2f}', color=col, ha='right', fontsize=6.2)
    h.annotate(f'most extreme sim\n{Jz.min():.2f}', xy=(Jz.min(), 1.5), xytext=(-3.7, 40), fontsize=6.2, arrowprops=dict(arrowstyle='->', lw=0.5))
    h.set_xlim(-9.8, 3.5); h.set_ylim(0, 100); h.set_xlabel(r'$z_{\rm comb}=(z_{\rm rank}+z_{\rm shape})/\sqrt{2+2\rho}$'); h.set_ylabel('Troughs')
    h.set_title(f'(d) Joint statistic, $n$ = {len(S2):,}')
    for k, (j, lab) in enumerate(((3, r'$\mathrm{mp\_rank}_X$'), (4, 'Non-radial energy fraction'))):
        a = fig.add_subplot(gs[1, 1 + k])
        a.scatter(S1[:, 0] * 1e6, S1[:, j], s=2.5, c=GREY, alpha=0.55, lw=0, rasterized=True, label=f'Set 1: deepest minimum ({len(S1):,} skies)')
        a.scatter(S2[:, 0] * 1e6, S2[:, j], s=2.5, c=SKY, alpha=0.55, lw=0, rasterized=True, label=r'Set 2: $T_5$ within $\pm$12 $\mu$K')
        key = {3: 'mp_rank_X', 4: 'nonradial_frac'}[j]
        for kk, col in cols.items():
            R = C['real'][kk]; a.scatter(R['T5'] * 1e6, R[key], s=60 if kk == 'SMICA' else 30, marker=mk[kk], c=col, edgecolors=K, lw=0.4, zorder=5)
        a.set_xlabel(r'Central depth $T_5$ [$\mu$K]'); a.set_ylabel(lab)
        if k == 0: a.legend(loc='upper left', fontsize=5.6, markerscale=2.5, handletextpad=0.1)
        a.set_title(['(e) Rank vs. depth', '(f) Shape vs. depth'][k])
    save(fig, 'fig3_cmb_coldspot_joint')


# ---------------------------------------------------------------- Fig. 4
def fig4():
    F = J('spec27_cmb_audit.json')['freq']['45,-30']
    panels = [('SMICA', 'SMICA', 'SMICA'), ('NILC', 'NILC', 'NILC'), ('Commander', 'Commander', 'Commander'),
              ('HFI100', 'HFI100', '100 GHz'), ('HFI143', 'HFI143', '143 GHz'), ('HFI217', 'HFI217', '217 GHz'),
              ('143-100', '143−100', r'143$-$100 GHz'), ('217-143', '217−143', r'217$-$143 GHz'), ('SMICA-Commander', 'SMICA−Commander', r'SMICA$-$Commander')]
    fig, ax = plt.subplots(3, 3, figsize=(COL, COL * 1.08))
    fig.subplots_adjust(left=0.01, right=0.95, bottom=0.01, top=0.94, wspace=0.45, hspace=0.34)
    for a, (f, key, t) in zip(ax.ravel(), panels):
        Dm = np.load(f'{AT}/spec27_freq_{f}.npy') * 1e6
        if '-' in f: Dm = Dm - np.nanmedian(Dm)
        lim = np.nanpercentile(np.abs(Dm), 99.5)
        im = a.imshow(Dm, cmap='RdBu_r', vmin=-lim, vmax=lim, origin='lower', extent=(10, -10, -10, 10), rasterized=True)
        a.add_patch(plt.Circle((0, 0), 2, fill=False, ec=K, lw=0.5, ls=':'))
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{t}\n$M_{{\\rm ring}}$ = {F[key]['ring2']:+.3f}", fontsize=6.0, pad=2)
        cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=4.8, length=1.5, pad=1)
    save(fig, 'fig4_cmb_blind_ring')


# ---------------------------------------------------------------- Fig. 5
def fig5():
    I = J('spec27_icecat1.json'); X = J('spec25_xray.json'); Fd = J('spec25_fields.json')
    fig = plt.figure(figsize=(FULL, 4.7))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.3, left=0.13, right=0.985, bottom=0.08, top=0.955, width_ratios=[1, 1.25])
    # (a) IceCat-1 z-scores
    a = fig.add_subplot(gs[0, 0])
    keys = ["('pair', 0.5)", "('pair', 1)", "('pair', 2)", 'overlap90', 'n_assoc_4fgl']
    lbl = [r'pairs $<0.5^\circ$', r'pairs $<1^\circ$', r'pairs $<2^\circ$', '90% contour overlaps', '4FGL blazar matches']
    smp = [('все', 'All', BLU), ('gold', 'Gold', ORG), ('SIGNAL ≥ 0.5', r'SIGNAL$\geq$0.5', GRN)]
    y = np.arange(len(keys))
    for i, (s, nm, col) in enumerate(smp):
        S = I['samples'][s]
        z = [(S['stats'][k]['real'] - S['stats'][k]['null_mean']) / S['stats'][k]['null_sd'] for k in keys]
        a.barh(y + (i - 1) * 0.26, z, 0.26, color=col, label=f"{nm} ($n$ = {S['n']})")
    a.axvspan(-2, 2, color='#ececec', zorder=0); a.axvline(0, color=K, lw=0.5)
    a.set_yticks(y); a.set_yticklabels(lbl, fontsize=6.6); a.invert_yaxis(); a.set_xlim(-3, 3)
    a.set_xlabel('$z$ vs. 1,000 RA scrambles'); a.legend(loc='lower right', fontsize=6)
    a.set_title(f"(a) IceCat-1 ({I['n_total']} tracks): clustering and blazar tests")
    # (b) sky map
    b = fig.add_subplot(gs[0, 1], projection='mollweide')
    moll = lambda ra: -np.radians(((np.asarray(ra, float) + 180) % 360) - 180)
    T = list(csv.DictReader(open(f'{CAT}/icecat1_tracks.tsv'), delimiter='\t'))
    ra = np.array([float(t['RA']) for t in T]); de = np.array([float(t['DEC']) for t in T]); gold = np.array(['gold' in t['I3TYPE'] for t in T])
    Bz = J('spec25_neutrino.json')['blazars']
    b.scatter(moll([q['ra'] for q in Bz]), np.radians([q['dec'] for q in Bz]), s=0.6, c=GREY, alpha=0.6, lw=0, rasterized=True,
              label=f'4FGL blazars/AGN ({len(Bz):,})')
    b.scatter(moll(ra[~gold]), np.radians(de[~gold]), s=3.5, c=SKY, lw=0, label=f'Bronze ({(~gold).sum()})')
    b.scatter(moll(ra[gold]), np.radians(de[gold]), s=5, marker='D', c=ORG, lw=0, label=f'Gold ({gold.sum()})')
    b.grid(color='#d0d0d0', lw=0.4); b.set_xticklabels([]); b.tick_params(labelsize=5.5)
    b.legend(loc='lower center', bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=6, markerscale=2)
    b.set_title('(b) IceCat-1 tracks and 4FGL blazars (equatorial)')
    # (c) Chandra AGN AUC
    c = fig.add_subplot(gs[1, 0])
    nm = {'phi_iso': r'$\Phi_{\rm iso}$', 'E_iso': r'$E_{\rm iso}$', 'pr_tile': 'tile PR', 'l12': r'$\lambda_1/\lambda_2$', 'nm': 'modes > noise',
          'spike': 'spike energy', 'R50': r'$R_{50}$', 'conc': 'concentration', 'ab': '$a/b$', 'peak_snr': 'peak S/N (matched)'}
    ks = list(X['compare']); yy = np.arange(len(ks))
    au = [X['compare'][k]['auc'] for k in ks]; pv = [X['compare'][k]['p'] for k in ks]
    c.hlines(yy, 0.5, au, color=GREY, lw=0.8); c.plot(au, yy, 'o', color=PUR, ms=4)
    for i, (u, p) in enumerate(zip(au, pv)): c.text(0.665, i, f'$p$ = {p:.2f}', va='center', fontsize=6)
    c.axvline(0.5, color=K, lw=0.6); c.set_xlim(0.35, 0.745); c.set_yticks(yy); c.set_yticklabels([nm[k] for k in ks], fontsize=6.4)
    c.set_ylim(len(ks) - 0.35, -0.75); c.set_xlabel('AUC (X-ray AGN vs. flux-matched galaxies)')
    c.set_title(f"(c) Chandra 7 Ms: {X['n_matched']} AGN vs. {X['n_ctrl']} controls")
    # (d) deep-field isotropy
    d = fig.add_subplot(gs[1, 1])
    order = [('ceers', 'CEERS F277W'), ('hudf', 'HUDF F160W'), ('smacs', 'SMACS F090W'), ('ring', 'S. Ring F090W'), ('cc', 'Cliffs F770W')]
    order = [(k, t) for k, t in order if k in Fd]
    for i, (k, t) in enumerate(order):
        q = Fd[k]['phi_iso']; w = Fd[k]['weyl_alpha']; col = [BLU, VER, GREY, GREY, GREY][i]
        d.errorbar(q[1], w[1], xerr=[[q[1] - q[0]], [q[2] - q[1]]], yerr=[[w[1] - w[0]], [w[2] - w[1]]], fmt='o', color=col, ms=4, lw=0.7, capsize=1.5)
        off = {'ceers': (-58, 10), 'hudf': (6, 12), 'smacs': (-14, -26), 'ring': (-64, 6), 'cc': (5, 3)}[k]
        d.annotate(f"{t}\n($b$ = {Fd[k]['b']:+.1f}$^\\circ$)", (q[1], w[1]), xytext=off, textcoords='offset points', fontsize=5.8, color=col)
    d.set_xlim(2.5, 10.5); d.set_xlabel(r'Median $\Phi_{\rm iso}$ (IQR)'); d.set_ylabel(r'Median Weyl exponent $\alpha$ (IQR)')
    d.set_title('(d) Five fields: scene, not sky direction')
    save(fig, 'fig5_null_controls')


if __name__ == '__main__':
    which = sys.argv[1:] or ['1', '2', '3', '4', '5']
    for w in which:
        {'1': fig1, '2': fig2, '3': fig3, '4': fig4, '5': fig5}[w]()
        print('fig', w, 'done', flush=True)
