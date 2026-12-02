"""SPEC_24 — part 1: tile-free isotropic Φ₁ (numbers); part 2: hunting dark gravitating mass in SMACS 0723.

Part 2 estimator (tile-free, per pixel): orientation of local elongation from the structure tensor of a
high-passed image (smooth halos of big galaxies removed, thin arcs/faint galaxies kept), e = a·exp(2iθ),
weight w = 1 where gradient energy ≥ 10× noise. Around a test point r0 with ring kernel K(|r−r0|; R):
    M_grav(r0) = −Σ K w a cos2(θ−φ) / Σ K w      (tangential E-mode, >0 around a lens)
    R_radial    = −M_grav                          (>0 for radial spikes of stars)
    B_×(r0)    = −Σ K w a sin2(θ−φ) / Σ K w      (curl; must be ≈ 0 for gravity)
Nulls: B-mode maps; block-randomised θ (16×16 px blocks get a random rotation, 200 realisations).
Ground truth: SIMBAD lensed images (LeG/LeI, Mahler+22 / Caminha+22 multiple images), the Sparkler, the BCG.
"""
import os, sys, json, csv, time, warnings
import multiprocessing as mp
import numpy as np
from scipy import ndimage as ndi, stats
from scipy.signal import fftconvolve
from astropy.io import fits
from astropy.wcs import WCS

HERE = os.path.dirname(os.path.abspath(__file__)); FD = os.path.join(HERE, 'forensic'); ATL = os.path.join(HERE, 'forensic_atlas')
sys.path.insert(0, FD)
import iso_phi as ip
warnings.filterwarnings('ignore')
SCALES = {'скопление': (150, 250, 350, 450), 'субгало': (40, 60, 90, 120)}
NNULL = 300
NPROC = int(os.environ.get('NPROC', os.cpu_count() or 4))
_G = {}


def _null_job(args):
    seed, R, sub = args
    rng = np.random.default_rng(seed); r1, r2 = block_randomise(_G['e1'], _G['e2'], rng)
    Mn, _, _ = aperture(r1, r2, _G['w'], R, sub)
    return Mn.astype(np.float32)


def orientation_field(img, sig):
    hp = img - ndi.gaussian_filter(img, 6)
    e1, e2, a, En = ip.structure_orientation(hp, sig, s=1.5, R=4.0)
    w = (En >= 10).astype(float)
    return e1, e2, a, w, En


def ring(R):
    h = int(1.8 * R) + 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]; r = np.hypot(yy, xx); ph = np.arctan2(yy, xx)
    K = np.exp(-(r - R) ** 2 / (2 * (0.3 * R) ** 2)) * (r >= 0.4 * R)
    return K, K * np.cos(2 * ph), K * np.sin(2 * ph)


def aperture(e1, e2, w, R, sub=4):
    """M_grav and B_× on a grid subsampled by `sub` (FFT convolution)."""
    E1 = ndi.zoom(w * e1, 1 / sub, order=1); E2 = ndi.zoom(w * e2, 1 / sub, order=1); W = ndi.zoom(w, 1 / sub, order=1)
    K, Kc, Ks = ring(R / sub)
    den = fftconvolve(W, K, mode='same')
    c1, s1 = fftconvolve(E1, Kc, mode='same'), fftconvolve(E1, Ks, mode='same')
    c2, s2 = fftconvolve(E2, Kc, mode='same'), fftconvolve(E2, Ks, mode='same')
    M = -(c1 + s2) / np.maximum(den, 1e-9)
    B = -(c2 - s1) / np.maximum(den, 1e-9)
    return M, B, den


def block_randomise(e1, e2, rng, b=16):
    H, W = e1.shape
    psi = rng.uniform(0, np.pi, ((H + b - 1) // b, (W + b - 1) // b))
    psi = np.kron(psi, np.ones((b, b)))[:H, :W]
    c, s = np.cos(2 * psi), np.sin(2 * psi)
    return e1 * c - e2 * s, e1 * s + e2 * c


def peaks(M, n=8, min_sep=12, edge=0):
    mx = ndi.maximum_filter(M, min_sep * 2 + 1); p = np.argwhere((M == mx) & np.isfinite(M))
    if edge: p = p[(p[:, 0] >= edge) & (p[:, 1] >= edge) & (p[:, 0] < M.shape[0] - edge) & (p[:, 1] < M.shape[1] - edge)]
    v = M[p[:, 0], p[:, 1]]; o = np.argsort(-v)[:n]
    return p[o], v[o]


def main():
    d = np.load(os.path.join(ATL, 'atlas_smacs.npz')); img = d['img'].astype(float)
    C = json.load(open(os.path.join(FD, 'census_smacs.json'))); sig = C['sigma']
    hdr = fits.Header.fromfile(os.path.join(FD, 'smacs_sci_header.fits')); w = WCS(hdr)
    y0, x0 = map(int, open(os.path.join(FD, 'smacs_crop.txt')).read().split(',')[:2])
    pix2sky = lambda y, x: tuple(float(v) for v in w.pixel_to_world_values(x + x0, y + y0))
    sky2pix = lambda ra, de: (lambda p: (float(p[1]) - y0, float(p[0]) - x0))(w.world_to_pixel_values(ra, de))

    t = time.time()
    e1, e2, a, wt, En = orientation_field(img, sig)
    print(f'orientation field {time.time()-t:.0f}s; weighted fraction {wt.mean():.3f}', flush=True)

    # ---- ground truth
    rows = list(csv.DictReader(open(os.path.join(FD, 'catalog_cache', 'smacs_simbad.csv'))))
    lens = [(r['main_id'], float(r['ra']), float(r['dec'])) for r in rows if r.get('otype') in ('LeG', 'LeI')]
    lp = np.array([sky2pix(ra, de) for _, ra, de in lens]); inside = (lp[:, 0] > 0) & (lp[:, 1] > 0) & (lp[:, 0] < 2400) & (lp[:, 1] < 2400)
    lp = lp[inside]; lens = [l for l, k in zip(lens, inside) if k]
    sparkler = next((sky2pix(l[1], l[2]) for l in lens if 'Sparkler' in l[0]), None)
    gal = [s for s in C['sources'] if s.get('otype') in ('галактика', 'галактика в скоплении') or (s.get('R50') or 0) > 8]
    # BCG: brightest catalogued cluster member (NED/SIMBAD z ≈ 0.39) nearest the lensed-image centre
    cm = [s for s in C['sources'] if s.get('z') and 0.37 <= s['z'] <= 0.41]
    lens_c0 = (float(np.median(lp[:, 0])), float(np.median(lp[:, 1])))
    bcg = max([s for s in cm if np.hypot(s['cy'] - lens_c0[0], s['cx'] - lens_c0[1]) < 400], key=lambda s: s['peak_snr'])
    bcg_yx = (bcg['cy'], bcg['cx']); stars = [s for s in C['sources'] if (s.get('otype') or '').startswith('звезда')]
    # R_radial at stars on the UNMASKED field (diffraction spikes are radial)
    rad = {}
    for R in (60, 150, 250):
        M0, B0, _ = aperture(e1, e2, wt, R, 4)
        rad[R] = [dict(id=s['id'], snr=s['peak_snr'], R_radial=float(-M0[int(s['cy'] / 4), int(s['cx'] / 4)]), B=float(B0[int(s['cy'] / 4), int(s['cx'] / 4)])) for s in stars]
    # mask stars (spikes would otherwise dominate the tangential search)
    yy_, xx_ = np.mgrid[:img.shape[0], :img.shape[1]]
    for s in stars:
        rm = 520 if s['peak_snr'] > 1e5 else (220 if s['peak_snr'] > 1e4 else 90)
        wt[np.hypot(yy_ - s['cy'], xx_ - s['cx']) < rm] = 0
    print('after star mask weighted fraction', round(float(wt.mean()), 3), flush=True)
    # lensed-image "centre": the point around which the multiple images are most tangential is unknown a priori;
    # use the median position of the lensed images (they ring the critical curve) as an independent reference
    lens_c = (float(np.median(lp[:, 0])), float(np.median(lp[:, 1])))
    print('lensed images on crop', len(lp), 'median centre', np.round(lens_c, 0), 'BCG', bcg['id'], np.round(bcg_yx, 0), bcg.get('who'), flush=True)

    rng = np.random.default_rng(0); res = dict(R_radial_stars=rad, scales={}, truth=dict(bcg=dict(id=bcg['id'], yx=bcg_yx, radec=pix2sky(*bcg_yx), who=bcg.get('who')),
                                                                       lens_centre=dict(yx=lens_c, radec=pix2sky(*lens_c)), n_lensed=len(lp),
                                                                       sparkler=dict(yx=sparkler, radec=pix2sky(*sparkler)) if sparkler else None))
    maps = {}
    sub = 4
    for grp, Rs in SCALES.items():
        for R in Rs:
            t = time.time()
            M, B, den = aperture(e1, e2, wt, R, sub)
            edge = int(R / sub)        # keep only points whose full ring lies on the image
            core = np.zeros_like(M, bool); core[edge:-edge, edge:-edge] = True
            Mm = np.where(core, M, np.nan)
            # nulls: B-mode and block-randomised θ
            nullmax, nullvals = [], []
            _G.update(e1=e1, e2=e2, w=wt)
            with mp.get_context('fork').Pool(NPROC) as pool:
                for Mn in pool.imap_unordered(_null_job, [(1000 * R + i, R, sub) for i in range(NNULL)]):
                    Mn = np.where(core, Mn, np.nan); nullmax.append(np.nanmax(Mn)); nullvals.append(Mn[np.isfinite(Mn)][::97])
            nullvals = np.concatenate(nullvals); nullmax = np.array(nullmax)
            pk, pv = peaks(np.nan_to_num(Mm, nan=-9), n=10, min_sep=max(3, int(R / sub / 2)))
            stats_ = dict(R=R, M_max=float(np.nanmax(Mm)), M_std=float(np.nanstd(Mm)), B_std=float(np.nanstd(np.where(core, B, np.nan))),
                          null_std=float(nullvals.std()), null_max_p95=float(np.percentile(nullmax, 95)), null_max_p99=float(np.percentile(nullmax, 99)))
            P = []
            for (yy, xx), v in zip(pk, pv):
                Y, X = yy * sub + sub / 2, xx * sub + sub / 2
                p_glob = float((np.sum(nullmax >= v) + 1) / (len(nullmax) + 1))
                lum = float(ndi.gaussian_filter(img, 8)[int(Y), int(X)] / sig)
                ds = min([np.hypot(Y - s['cy'], X - s['cx']) for s in stars]) if stars else 1e9
                P.append(dict(y=Y, x=X, M=float(v), B=float(B[yy, xx]), p_global=p_glob, radec=pix2sky(Y, X),
                              d_bcg=float(np.hypot(Y - bcg_yx[0], X - bcg_yx[1])), d_lens_centre=float(np.hypot(Y - lens_c[0], X - lens_c[1])),
                              d_star=float(ds), light_sigma=lum))
            sB = float(np.nanstd(np.where(core, B, np.nan)))
            for q in P: q['snr_B'] = q['M'] / sB
            bmax = float(np.nanmax(np.abs(np.where(core, B, np.nan))))
            stats_['B_absmax'] = bmax
            stats_['peaks'] = P
            # radial test at stars: R_radial = −M at the star position
            stats_['R_radial_at_stars'] = [dict(id=s['id'], R_radial=float(-M[int(s['cy'] / sub), int(s['cx'] / sub)])) for s in stars
                                           if core[int(s['cy'] / sub), int(s['cx'] / sub)]]
            # M at the lensed-image centre and at the BCG vs the null distribution of pointwise values
            for nm, (yy, xx) in (('lens_centre', lens_c), ('bcg', bcg_yx)):
                ii, jj = int(yy / sub), int(xx / sub)
                if core[ii, jj]:
                    v = float(M[ii, jj]); stats_[f'M_at_{nm}'] = v; stats_[f'B_at_{nm}'] = float(B[ii, jj])
                    stats_[f'p_point_{nm}'] = float((np.sum(nullvals >= v) + 1) / (len(nullvals) + 1))
                    stats_[f'snrB_at_{nm}'] = v / float(np.nanstd(np.where(core, B, np.nan)))
            res['scales'][f'{grp}:{R}'] = stats_; maps[R] = (M.astype(np.float32), B.astype(np.float32))
            top = P[0] if P else {}
            print(f'{grp} R={R}: M max {stats_["M_max"]:.3f}, null max p95 {stats_["null_max_p95"]:.3f} p99 {stats_["null_max_p99"]:.3f}; '
                  f'σ(M) {stats_["M_std"]:.3f} σ(B) {stats_["B_std"]:.3f} σ(null) {stats_["null_std"]:.3f}; top peak p={top.get("p_global")} '
                  f'd_lens {top.get("d_lens_centre", 0):.0f} d_bcg {top.get("d_bcg", 0):.0f} d_star {top.get("d_star", 0):.0f}; '
                  f'M@lens {stats_.get("M_at_lens_centre")} ({stats_.get("snrB_at_lens_centre")} σ_B) M@bcg {stats_.get("M_at_bcg")} ({stats_.get("snrB_at_bcg")} σ_B); top/σ_B {top.get("snr_B")}, |B|max/σ_B {stats_["B_absmax"]/max(stats_["B_std"],1e-9):.1f}; {time.time()-t:.0f}s', flush=True)
    # tangential profile around the lensed-image centre and the BCG (classic γ_t(r)) + cross
    prof = {}
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    for nm, (cy, cx) in (('lens_centre', lens_c), ('bcg', bcg_yx)):
        r = np.hypot(yy - cy, xx - cx); ph = np.arctan2(yy - cy, xx - cx)
        gt = -(e1 * np.cos(2 * ph) + e2 * np.sin(2 * ph)); gx_ = -(e2 * np.cos(2 * ph) - e1 * np.sin(2 * ph))
        bins = np.arange(40, 1200, 80); out = []
        for lo in bins:
            m = (r >= lo) & (r < lo + 80) & (wt > 0)
            if m.sum() > 200:
                # error from 16-px block bootstrap would be ideal; use block-randomised nulls cheaply
                out.append(dict(r=float(lo + 40), gt=float(gt[m].mean()), gx=float(gx_[m].mean()), n=int(m.sum())))
        nb = []
        for i in range(60):
            r1, r2 = block_randomise(e1, e2, rng); g = -(r1 * np.cos(2 * ph) + r2 * np.sin(2 * ph))
            nb.append([g[(r >= lo) & (r < lo + 80) & (wt > 0)].mean() for lo in bins if ((r >= lo) & (r < lo + 80) & (wt > 0)).sum() > 200])
        nb = np.array(nb).std(0)
        for o, s_ in zip(out, nb): o['null_sd'] = float(s_)
        prof[nm] = out
    for P_ in prof.values():
        rb = float(np.sqrt(np.mean([o['gx'] ** 2 for o in P_])))
        for o in P_: o['B_rms'] = rb
    res['profiles'] = prof
    np.savez_compressed(os.path.join(ATL, 'darklens_smacs.npz'), e1=e1[::4, ::4].astype(np.float32), e2=e2[::4, ::4].astype(np.float32),
                        w=wt[::4, ::4].astype(np.float32), **{f'M{R}': m[0] for R, m in maps.items()}, **{f'B{R}': m[1] for R, m in maps.items()}, lens=lp)
    json.dump(res, open(os.path.join(FD, 'darklens_results.json'), 'w'), indent=1, default=float)
    for nm, P in prof.items():
        print('γ_t profile around', nm, '(r, γt/σ_null, γ×/σ_null, γt/rms(γ×))', [(o['r'], round(o['gt'] / o['null_sd'], 1), round(o['gx'] / o['null_sd'], 1), round(o['gt'] / o['B_rms'], 1)) for o in P])
    print('R_radial at stars', {R: [(q['id'], round(q['R_radial'], 2), round(q['B'], 2)) for q in v] for R, v in res['R_radial_stars'].items()})


if __name__ == '__main__' and not (len(sys.argv) > 1 and sys.argv[1] == 'spec26'):
    main()


# ============================================================================ SPEC_26: true dark-region test
SPIKE_ANGLES = (0.0, 29.0, 90.0, 151.0)      # JWST 6+2 spike axes in this frame (measured in iso_geometry.json), mod 180°


def star_mask(shape, stars, scale=1.0):
    """Discs + diffraction-spike corridors (6+2 JWST spikes) for every catalogued star."""
    H, W = shape; yy, xx = np.mgrid[:H, :H if H == W else W]
    m = np.zeros(shape, bool)
    for s in stars:
        cy, cx = s['cy'] * scale, s['cx'] * scale
        big = s['peak_snr'] > 1e5; mid = s['peak_snr'] > 1e4
        L = (1100 if big else (450 if mid else 150)) * scale; hw = (30 if big else (16 if mid else 8)) * scale; rd = (160 if big else (70 if mid else 25)) * scale
        dy, dx = yy - cy, xx - cx; r = np.hypot(dy, dx)
        m |= r < rd
        for a in SPIKE_ANGLES:
            t = np.radians(a); along = dx * np.cos(t) + dy * np.sin(t); perp = np.abs(-dx * np.sin(t) + dy * np.cos(t))
            m |= (np.abs(along) < L) & (perp < hw)
    return m


def dark_regions(img, sig, stars, centre, bcg, tag, scale=1.0, out_png=None):
    """Brightness-matched comparison of DARK inter-galactic pixels inside the lens well vs the outer field."""
    H, W = img.shape
    sky = np.median(img[np.isfinite(img)]); sm = ndi.gaussian_filter(img - sky, 2.0)
    s_sm = float(np.median(np.abs(sm - np.median(sm))) / 0.6745)
    I = sm / s_sm                                                        # smoothed brightness in σ_smooth units
    core = ndi.binary_dilation(I > 6, iterations=int(14 * scale))       # bright galaxy cores (incl. cluster members), dilated
    smask = star_mask(img.shape, stars, scale)
    dark = (~core) & (~smask) & (I > -1) & (I < 5)
    res = {}
    for hp_name, hp_sigma in (('без фильтра', None), ('high-pass σ=24 (без ICL)', 24 * scale)):
        base = img if hp_sigma is None else img - ndi.gaussian_filter(img, hp_sigma)
        P, E = ip.iso_phi(base, sig, centered=False)          # SPEC_27 fix: Φ_iso/E recomputed on the filtered image
        e1, e2, a, En = ip.structure_orientation(base, sig, s=1.5, R=4.0)
        wsoft = np.clip((En - 1.2) / 5, 0, 1) * dark                      # soft weight (SPEC_26), dark pixels only
        yy, xx = np.mgrid[:H, :W]
        def tang(cy, cx, rmin, rmax, wmask):
            r = np.hypot(yy - cy, xx - cx); ph = np.arctan2(yy - cy, xx - cx); m = (r >= rmin) & (r < rmax)
            ww = wsoft * m * wmask
            gt = -(e1 * np.cos(2 * ph) + e2 * np.sin(2 * ph)); gx = -(e2 * np.cos(2 * ph) - e1 * np.sin(2 * ph))
            sw = ww.sum(); return (float((ww * gt).sum() / sw), float((ww * gx).sum() / sw), float(sw)) if sw > 0 else (np.nan, np.nan, 0.0)
        bins = {'тёмные −1…0.5σ': (I > -1) & (I < 0.5), 'полутёмные 0.5…1.5σ': (I >= 0.5) & (I < 1.5), 'тусклые 1.5…3σ': (I >= 1.5) & (I < 3)}
        rows = {}
        rng = np.random.default_rng(7)
        r_all = np.hypot(yy - centre[0], xx - centre[1])
        well = (r_all >= 80 * scale) & (r_all < 520 * scale); outer = (r_all >= 850 * scale) & (r_all < 1180 * scale)
        for bn, bm in bins.items():
            d = dark & bm
            row = dict(n_well=int((d & well).sum()), n_outer=int((d & outer).sum()))
            for nm, F in (('phi_iso', P), ('E_iso', E), ('aniso_a', a)):
                A_, B_ = F[d & well], F[d & outer]
                A_, B_ = A_[np.isfinite(A_)], B_[np.isfinite(B_)]
                if len(A_) > 50 and len(B_) > 50:
                    # pixels are correlated: test on 32×32 block means
                    def blk(mask):
                        v = []
                        for by in range(0, H, int(32 * scale)):
                            for bx in range(0, W, int(32 * scale)):
                                mm = mask[by:by + int(32 * scale), bx:bx + int(32 * scale)]
                                if mm.sum() > 30: v.append(float(np.nanmedian(F[by:by + int(32 * scale), bx:bx + int(32 * scale)][mm])))
                        return np.array(v)
                    a1, b1 = blk(d & well), blk(d & outer)
                    p = float(stats.mannwhitneyu(a1, b1).pvalue) if len(a1) > 3 and len(b1) > 3 else np.nan
                    row[nm] = dict(well=float(np.median(A_)), outer=float(np.median(B_)), n_blocks=[len(a1), len(b1)], p_blocks=p)
            gt, gx, sw = tang(centre[0], centre[1], 80 * scale, 520 * scale, bm)
            # null: the same statistic around 60 random centres whose 80–520 px ring lies on the image
            nul = []
            for _ in range(60):
                cy, cx = rng.uniform(0.25 * H, 0.75 * H), rng.uniform(0.25 * W, 0.75 * W)
                if np.hypot(cy - centre[0], cx - centre[1]) < 300 * scale: continue
                nul.append(tang(cy, cx, 80 * scale, 520 * scale, bm)[0])
            nul = np.array([v for v in nul if np.isfinite(v)])
            gtb, gxb, _ = tang(bcg[0], bcg[1], 80 * scale, 520 * scale, bm)
            row['gamma'] = dict(gt=gt, gx=gx, weight=sw, gt_bcg=gtb, gx_bcg=gxb, null_mean=float(nul.mean()), null_sd=float(nul.std()),
                                z=float((gt - nul.mean()) / nul.std()), p_two=float((np.sum(np.abs(nul - nul.mean()) >= abs(gt - nul.mean())) + 1) / (len(nul) + 1)))
            rows[bn] = row
        res[hp_name] = rows
    res['dark_fraction'] = float(dark.mean()); res['masked_star'] = float(smask.mean()); res['masked_core'] = float(core.mean())
    if out_png:
        from PIL import Image
        lo, hi = np.percentile(img, [5, 99.7]); v = np.arcsinh(10 * np.clip((img - lo) / (hi - lo), 0, 1)) / np.arcsinh(10)
        rgb = np.stack([v, v, v], -1)
        rgb[~dark] = rgb[~dark] * 0.0 + np.array([0.02, 0.02, 0.03])        # everything bright/masked → black
        dv = np.clip((I + 1) / 6, 0, 1)                                     # dark pixels → stretched bluish
        rgb[dark] = np.stack([0.25 * dv, 0.55 * dv + 0.05, 0.9 * dv + 0.1], -1)[dark]
        r_all = np.hypot(*np.mgrid[:H, :W] - np.array(centre)[:, None, None])
        ringm = (np.abs(r_all - 80 * scale) < 2) | (np.abs(r_all - 520 * scale) < 2) | (np.abs(r_all - 850 * scale) < 2) | (np.abs(r_all - 1180 * scale) < 2)
        rgb[ringm] = [1.0, 0.76, 0.35]
        Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((1800, int(1800 * H / W)), Image.LANCZOS).save(out_png, quality=88)
    return res


def spec26():
    from astropy.io import fits; from astropy.wcs import WCS
    C = json.load(open(os.path.join(FD, 'census_smacs.json'))); stars = [s for s in C['sources'] if (s.get('otype') or '').startswith('звезда')]
    R = json.load(open(os.path.join(FD, 'darklens_results.json')))
    centre = tuple(R['truth']['lens_centre']['yx']); bcg = tuple(R['truth']['bcg']['yx'])
    img = np.load(os.path.join(ATL, 'atlas_smacs.npz'))['img'].astype(float)
    out = {'F090W': dark_regions(img, C['sigma'], stars, centre, bcg, 'f090w', 1.0, os.path.join(ATL, 'smacs_dark_regions.jpg'))}
    print('F090W', json.dumps(out['F090W'], ensure_ascii=False, default=float)[:3000], flush=True)
    f200 = os.path.join(os.path.expanduser('~/forensic/data'), 'smacs_f200w_i2d.fits')
    if os.path.exists(f200) and os.path.getsize(f200) >= 1762329600:
        h90 = fits.Header.fromfile(os.path.join(FD, 'smacs_sci_header.fits')); w90 = WCS(h90)
        y0, x0 = map(int, open(os.path.join(FD, 'smacs_crop.txt')).read().split(',')[:2])
        with fits.open(f200, memmap=True) as hd:
            w2 = WCS(hd['SCI'].header)
            ra, de = w90.pixel_to_world_values(np.array([x0, x0 + 2400]), np.array([y0, y0 + 2400]))
            px, py = w2.world_to_pixel_values(ra, de)
            X0, X1 = int(min(px)), int(max(px)); Y0, Y1 = int(min(py)), int(max(py))
            im2 = hd['SCI'].data[Y0:Y1, X0:X1].astype(float)
        im2 = np.where(np.isfinite(im2), im2, 0.0); sc = im2.shape[1] / 2400
        d = np.diff(im2, axis=1); s2 = float(np.median(np.abs(d - np.median(d))) / 0.6745 / np.sqrt(2))
        # map F090W pixel positions → F200W crop pixels via WCS
        def to2(yx):
            r_, d_ = w90.pixel_to_world_values(yx[1] + x0, yx[0] + y0); p_ = w2.world_to_pixel_values(r_, d_); return (float(p_[1]) - Y0, float(p_[0]) - X0)
        st2 = [dict(s, cy=to2((s['cy'], s['cx']))[0] / sc, cx=to2((s['cy'], s['cx']))[1] / sc) for s in stars]
        out['F200W'] = dark_regions(im2, s2, st2, tuple(np.array(to2(centre))), tuple(np.array(to2(bcg))), 'f200w', sc, os.path.join(ATL, 'smacs_dark_regions_f200w.jpg'))
        out['F200W']['crop'] = [Y0, Y1, X0, X1]; out['F200W']['scale'] = sc
        np.save(os.path.join(ATL, 'smacs_f200w_crop.npy'), im2.astype(np.float32))
        print('F200W', json.dumps(out['F200W'], ensure_ascii=False, default=float)[:3000], flush=True)
    json.dump(out, open(os.path.join(FD, 'spec26_dark_regions.json'), 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'spec26':
    spec26(); sys.exit(0)
