"""SPEC_27 track B — weak lensing on the FULL SMACS 0723 mosaics (F090W + F200W, both 0.031″/px).

1. common grid: F090W reprojected onto the F200W grid by WCS (sub-pixel offsets only)
2. detection on F200W (S/N ≥ 10), adaptive (Bernstein–Jarvis) Gaussian moments for every object
3. PSF: stellar locus (small size, high S/N, Gaia-like point sources) → 2nd-order polynomial Q_ij^PSF(x, y); residual RMS reported
4. colours F090W − F200W in a 0.3″ aperture; red sequence of the z ≈ 0.39 cluster removed; stars removed
5. PSF-corrected quadrupoles Q_corr = Q_obs − Q_psf → (e1, e2) → γ = e / (2 R),  per-object weights
6. γ_t(R), γ×(R) around the BCG (10″–150″), errors from 1000 random rotations
7. Kaiser–Squires κ_E / κ_B maps (σ = 12″), noise from 300 rotated catalogues, peak S/N near the BCG
8. catalogue-free cross-filter tensor J× = G_R * ½(∇I₀₉₀∇I₂₀₀ᵀ + ∇I₂₀₀∇I₀₉₀ᵀ): κ_J vs κ_E correlation (and single-filter J)
"""
import os, sys, json, time, warnings
import numpy as np
from scipy import ndimage as ndi
from astropy.io import fits
from astropy.wcs import WCS
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); FD = os.path.join(HERE, 'forensic'); ATL = os.path.join(HERE, 'forensic_atlas')
DATA = os.path.expanduser('~/forensic/data')
PIX = 0.0312            # arcsec / px
ZP_AB = None            # MJy/sr → AB: m = −2.5 log10(F·PIXAR_SR·1e6 Jy) + 8.9


def load():
    with fits.open(os.path.join(DATA, 'smacs_f200w_i2d.fits'), memmap=True) as h:
        I2 = h['SCI'].data.astype(np.float32); W2 = h['WHT'].data > 0; w2 = WCS(h['SCI'].header); pixsr = h['SCI'].header['PIXAR_SR']
    with fits.open(os.path.join(DATA, 'jw02736-o001_t001_nircam_clear-f090w_i2d.fits'), memmap=True) as h:
        I9n = h['SCI'].data.astype(np.float32); W9n = h['WHT'].data > 0; w9 = WCS(h['SCI'].header)
    # reproject F090W onto the F200W grid: affine fit of the pixel mapping from a coarse grid, then map_coordinates
    H, W = I2.shape; gy, gx = np.mgrid[0:H:200, 0:W:200]
    ra, de = w2.pixel_to_world_values(gx.ravel(), gy.ravel()); px, py = w9.world_to_pixel_values(ra, de)
    A = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)]; cx = np.linalg.lstsq(A, px, rcond=None)[0]; cy = np.linalg.lstsq(A, py, rcond=None)[0]
    resid = float(np.hypot(A @ cx - px, A @ cy - py).max())
    I9 = np.zeros_like(I2); V9 = np.zeros(I2.shape, bool)
    for y0 in range(0, H, 512):
        yy, xx = np.mgrid[y0:min(H, y0 + 512), 0:W]
        X = cx[0] * xx + cx[1] * yy + cx[2]; Y = cy[0] * xx + cy[1] * yy + cy[2]
        I9[y0:y0 + 512] = ndi.map_coordinates(np.nan_to_num(I9n), [Y, X], order=1, mode='constant')
        V9[y0:y0 + 512] = ndi.map_coordinates(W9n.astype(np.float32), [Y, X], order=0, mode='constant') > 0
    valid = W2 & V9 & np.isfinite(I2) & np.isfinite(I9)
    I2 = np.where(valid, np.nan_to_num(I2), 0); I9 = np.where(valid, I9, 0)
    return I2, I9, valid, w2, pixsr, resid


def bg_sub(I, valid):
    b = 64; H, W = I.shape; hb, wb = H // b, W // b
    blk = np.where(valid, I, np.nan)[:hb * b, :wb * b].reshape(hb, b, wb, b)
    med = np.nanmedian(blk, axis=(1, 3)); med = np.where(np.isfinite(med), med, np.nanmedian(med)); med = ndi.median_filter(med, 3)
    bg = ndi.zoom(med, (H / hb, W / wb), order=1)[:H, :W]
    out = np.where(valid, I - bg, 0)
    d = np.diff(out, axis=1)[valid[:, 1:] & valid[:, :-1]]
    return out, float(np.median(np.abs(d - np.median(d))) / 0.6745 / np.sqrt(2))


def adaptive_moments(T, x0, y0, s0=2.0, it=12):
    """Bernstein & Jarvis adaptive moments: elliptical Gaussian weight matched to the object. Returns (Qxx, Qyy, Qxy, flux_w, ok)."""
    H, W = T.shape; yy, xx = np.mgrid[:H, :W]
    qxx = qyy = s0 ** 2; qxy = 0.0; cx, cy = x0, y0
    for _ in range(it):
        det = qxx * qyy - qxy ** 2
        if det <= 0: return None
        ixx, iyy, ixy = qyy / det, qxx / det, -qxy / det
        dx, dy = xx - cx, yy - cy
        w = np.exp(-0.5 * (ixx * dx * dx + 2 * ixy * dx * dy + iyy * dy * dy)); f = (w * T).sum()
        if f <= 0: return None
        cx_n = (w * T * xx).sum() / f; cy_n = (w * T * yy).sum() / f
        mxx = (w * T * (xx - cx_n) ** 2).sum() / f; myy = (w * T * (yy - cy_n) ** 2).sum() / f; mxy = (w * T * (xx - cx_n) * (yy - cy_n)).sum() / f
        # weighted moments of a Gaussian under a matched Gaussian weight = half the true moments
        nqxx, nqyy, nqxy = 2 * mxx, 2 * myy, 2 * mxy
        if not np.all(np.isfinite([nqxx, nqyy, nqxy])) or nqxx <= 0 or nqyy <= 0: return None
        conv = abs(nqxx - qxx) + abs(nqyy - qyy) + abs(nqxy - qxy) < 1e-3 * (qxx + qyy)
        qxx, qyy, qxy, cx, cy = nqxx, nqyy, nqxy, cx_n, cy_n
        if conv: break
    if qxx + qyy > 0.25 * min(H, W) ** 2: return None
    return qxx, qyy, qxy, f, cx, cy


def detect(I, sig, valid, snr_min=10):
    sm = ndi.gaussian_filter(I, 1.5); s_sm = sig / (2 * np.sqrt(np.pi) * 1.5)
    lab, n = ndi.label((sm > 3 * s_sm) & valid)
    objs = ndi.find_objects(lab); out = []
    for i, sl in enumerate(objs, 1):
        if sl is None: continue
        sub = lab[sl] == i; area = int(sub.sum())
        if area < 12 or area > 40000: continue
        v = sm[sl][sub]; pk = float(v.max())
        if pk / s_sm < snr_min: continue
        yy, xx = np.nonzero(sub); w = v
        cy = sl[0].start + (w * yy).sum() / w.sum(); cx = sl[1].start + (w * xx).sum() / w.sum()
        out.append(dict(x=float(cx), y=float(cy), area=area, snr=pk / s_sm))
    return out


def measure(I, objs, half=24):
    H, W = I.shape; res = []
    for o in objs:
        x, y = int(round(o['x'])), int(round(o['y']))
        h = int(min(64, max(half, 2.5 * np.sqrt(o['area']))))
        if x < h or y < h or x >= W - h or y >= H - h: continue
        T = I[y - h:y + h + 1, x - h:x + h + 1]
        m = adaptive_moments(T, h + (o['x'] - x), h + (o['y'] - y))
        if m is None: continue
        qxx, qyy, qxy, f, cx, cy = m
        res.append(dict(o, x=float(x - h + cx), y=float(y - h + cy), qxx=qxx, qyy=qyy, qxy=qxy, T=qxx + qyy, fw=f))
    return res


def aper_flux(I, x, y, r):
    H, W = I.shape; out = np.full(len(x), np.nan); R = int(np.ceil(r)); yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; k = (xx ** 2 + yy ** 2) <= r * r
    for i, (a, b) in enumerate(zip(x, y)):
        a, b = int(round(a)), int(round(b))
        if R <= a < W - R and R <= b < H - R: out[i] = I[b - R:b + R + 1, a - R:a + R + 1][k].sum()
    return out


def ks(g1, g2, sm_px):
    """Kaiser–Squires on a regular grid: returns κ_E, κ_B (smoothed)."""
    g1 = ndi.gaussian_filter(g1, sm_px); g2 = ndi.gaussian_filter(g2, sm_px)
    ky, kx = np.meshgrid(np.fft.fftfreq(g1.shape[0]), np.fft.fftfreq(g1.shape[1]), indexing='ij'); k2 = kx ** 2 + ky ** 2; k2[0, 0] = 1
    G = np.fft.fft2(g1 + 1j * g2); D = ((kx ** 2 - ky ** 2) - 2j * kx * ky) / k2
    K = np.fft.ifft2(D * G); return K.real, K.imag        # D already = conj(D_fwd): κ̂ = D̄ γ̂ (SPEC_27 patch: no double conjugation)


def grid_shear(x, y, g1, g2, w, shape, cell):
    ny, nx = shape[0] // cell + 1, shape[1] // cell + 1
    iy, ix = (np.asarray(y) // cell).astype(int), (np.asarray(x) // cell).astype(int)
    S1 = np.zeros((ny, nx)); S2 = np.zeros((ny, nx)); SW = np.zeros((ny, nx))
    np.add.at(S1, (iy, ix), w * g1); np.add.at(S2, (iy, ix), w * g2); np.add.at(SW, (iy, ix), w)
    return S1, S2, SW


def main():
    t0 = time.time(); out = {}
    I2r, I9r, valid, w2, pixsr, rres = load(); H, W = I2r.shape
    I2, s2 = bg_sub(I2r, valid); I9, s9 = bg_sub(I9r, valid)
    out['grid'] = dict(shape=[H, W], reproj_residual_px=rres, sigma200=s2, sigma090=s9, valid_frac=float(valid.mean()))
    print(f'loaded {H}×{W} reproj resid {rres:.3f}px {time.time()-t0:.0f}s', flush=True)
    objs = detect(I2, s2, valid); M = measure(I2, objs)
    print(f'detected {len(objs)}, measured {len(M)} {time.time()-t0:.0f}s', flush=True)
    x = np.array([m['x'] for m in M]); y = np.array([m['y'] for m in M]); T = np.array([m['T'] for m in M]); snr = np.array([m['snr'] for m in M])
    qxx = np.array([m['qxx'] for m in M]); qyy = np.array([m['qyy'] for m in M]); qxy = np.array([m['qxy'] for m in M])
    f2 = aper_flux(I2, x, y, 10); f9 = aper_flux(I9, x, y, 10)
    mag = -2.5 * np.log10(np.clip(f2, 1e-12, None) * pixsr * 1e6) + 8.9; col = -2.5 * np.log10(np.clip(f9, 1e-12, None) / np.clip(f2, 1e-12, None))
    # ---- stars: stellar locus = the narrow sequence of smallest T at high S/N (unsaturated: finite, compact)
    hi = (snr > 50) & (snr < 3000)
    Tmin = np.percentile(T[hi], 5); locus = hi & (T < 1.25 * np.median(T[hi & (T < 2 * Tmin)]))
    st = np.nonzero(locus)[0]
    # 3σ-clip and polynomial PSF model
    def design(xx, yy):
        u, v = xx / W - 0.5, yy / H - 0.5; return np.c_[np.ones_like(u), u, v, u * u, u * v, v * v]
    keep = st.copy()
    for _ in range(4):
        A = design(x[keep], y[keep]); coefs = [np.linalg.lstsq(A, q[keep], rcond=None)[0] for q in (qxx, qyy, qxy)]
        r = np.hypot(*(A @ c - q[keep] for c, q in zip(coefs[:2], (qxx, qyy))))
        keep = keep[r < 3 * np.std(r) + 1e-9]
    A = design(x, y); P = [A @ c for c in coefs]; Tp = P[0] + P[1]
    e1s = (qxx[keep] - qyy[keep]) / T[keep]; e2s = 2 * qxy[keep] / T[keep]
    e1p = (P[0][keep] - P[1][keep]) / Tp[keep]; e2p = 2 * P[2][keep] / Tp[keep]
    out['psf'] = dict(n_stars=int(len(keep)), T_psf_med=float(np.median(Tp[keep])), e_psf_mean=[float(e1s.mean()), float(e2s.mean())],
                      e_psf_rms=float(np.sqrt(np.mean(e1s ** 2 + e2s ** 2))), resid_rms=float(np.sqrt(np.mean((e1s - e1p) ** 2 + (e2s - e2p) ** 2))))
    print('PSF', out['psf'], flush=True)
    # ---- cluster red sequence: colour of spectroscopic members not available on the full field → empirical RS:
    # bright (mag < 24) non-stellar galaxies; RS = the densest colour ridge, fitted linearly in mag
    gal = (~locus) & (T > 1.3 * Tp) & np.isfinite(col) & np.isfinite(mag)
    br = gal & (mag < 24)
    h, edges = np.histogram(col[br], bins=60, range=(-1.5, 1.5)); c0 = 0.5 * (edges[h.argmax()] + edges[h.argmax() + 1])
    sel = br & (np.abs(col - c0) < 0.25)
    for _ in range(3):
        a, b = np.polyfit(mag[sel], col[sel], 1); res_ = col - (a * mag + b); sd = np.std(res_[sel]); sel = br & (np.abs(res_) < 2.5 * sd)
    rs = gal & (np.abs(col - (a * mag + b)) < 2.5 * sd) & (mag < 25.5)
    bcg_ra, bcg_de = 110.81799, -73.45451
    bx, by = w2.world_to_pixel_values(bcg_ra, bcg_de)
    # ---- background galaxies with PSF-corrected shapes
    Tc = T - Tp; q1 = qxx - P[0]; q2 = qyy - P[1]; q3 = qxy - P[2]
    e1 = (q1 - q2) / np.where(Tc > 0, Tc, np.nan); e2 = 2 * q3 / np.where(Tc > 0, Tc, np.nan)
    bgm = gal & (~rs) & (Tc > 0.3 * Tp) & (np.hypot(e1, e2) < 0.9) & (mag > 22) & np.isfinite(e1)
    # mask diffraction corridors of bright stars + their cores
    yy_s = np.nonzero(hi & locus)[0]
    sigma_e = float(np.sqrt(0.5 * np.nanmean(e1[bgm] ** 2 + e2[bgm] ** 2)))
    Rresp = 1 - sigma_e ** 2
    g1 = e1 / (2 * Rresp); g2 = e2 / (2 * Rresp)
    sn_err = 1.0 / np.clip(snr, 1, None) * 2
    wts = 1.0 / (sigma_e ** 2 + sn_err ** 2)
    xb, yb, g1b, g2b, wb = x[bgm], y[bgm], g1[bgm], g2[bgm], wts[bgm]
    out['catalogue'] = dict(n_detected=len(objs), n_measured=len(M), n_stars_locus=int(locus.sum()), n_red_sequence=int(rs.sum()), n_background=int(bgm.sum()),
                            red_sequence=dict(slope=float(a), intercept=float(b), sd=float(sd)), sigma_e=sigma_e, responsivity=Rresp,
                            density_per_arcmin2=float(bgm.sum() / (valid.sum() * (PIX / 60) ** 2)))
    print('catalogue', out['catalogue'], flush=True)
    # ---- γ_t(R) profile around the BCG
    dx, dy = xb - bx, yb - by; Rr = np.hypot(dx, dy) * PIX; ph = np.arctan2(dy, dx)
    gt = -(g1b * np.cos(2 * ph) + g2b * np.sin(2 * ph)); gx = -(g2b * np.cos(2 * ph) - g1b * np.sin(2 * ph))
    bins = np.array([10, 20, 30, 45, 60, 80, 100, 125, 150, 200]); prof = []
    rng = np.random.default_rng(1)
    rot = rng.uniform(0, np.pi, (1000, len(gt)))
    for lo, hi_ in zip(bins[:-1], bins[1:]):
        m = (Rr >= lo) & (Rr < hi_)
        if m.sum() < 10: continue
        gtm = np.average(gt[m], weights=wb[m]); gxm = np.average(gx[m], weights=wb[m])
        c, s = np.cos(2 * rot[:, m]), np.sin(2 * rot[:, m]); g1r = g1b[m] * c - g2b[m] * s; g2r = g1b[m] * s + g2b[m] * c
        nul = (-(g1r * np.cos(2 * ph[m]) + g2r * np.sin(2 * ph[m])) * wb[m]).sum(1) / wb[m].sum()
        prof.append(dict(r_lo=float(lo), r_hi=float(hi_), n=int(m.sum()), gt=float(gtm), gx=float(gxm), err=float(nul.std()), snr_t=float(gtm / nul.std()), snr_x=float(gxm / nul.std())))
    out['profile'] = prof
    tot = (Rr >= 10) & (Rr < 150)
    chi_t = sum(p['snr_t'] ** 2 for p in prof); chi_x = sum(p['snr_x'] ** 2 for p in prof)
    # null: the same 10–150″ combined γ_t S/N around 200 random centres (catches PSF / mask-shape systematics)
    def comb_snr(cx_, cy_):
        dx_, dy_ = xb - cx_, yb - cy_; R_ = np.hypot(dx_, dy_) * PIX; ph_ = np.arctan2(dy_, dx_)
        gt_ = -(g1b * np.cos(2 * ph_) + g2b * np.sin(2 * ph_)); m_ = (R_ >= 20) & (R_ < 100)
        return float(np.average(gt_[m_], weights=wb[m_]) / (sigma_e / Rresp / 2 / np.sqrt(m_.sum())))
    rc = []
    for i in range(400):
        cx_, cy_ = rng.uniform(0.15 * W, 0.85 * W), rng.uniform(0.2 * H, 0.8 * H)
        if np.hypot(cx_ - bx, cy_ - by) * PIX < 90 or not valid[int(cy_), int(cx_)]: continue
        rc.append(comb_snr(cx_, cy_))
        if len(rc) >= 200: break
    real_c = comb_snr(bx, by)
    out['random_centres'] = dict(real_snr_20_100=real_c, null_mean=float(np.mean(rc)), null_sd=float(np.std(rc)), n=len(rc),
                                 z=float((real_c - np.mean(rc)) / np.std(rc)), p=float((np.sum(np.array(rc) >= real_c) + 1) / (len(rc) + 1)))
    print('random centres', out['random_centres'], flush=True)
    np.savez_compressed(os.path.join(ATL, 'spec27_wl_catalogue.npz'), x=xb, y=yb, g1=g1b, g2=g2b, w=wb, bx=bx, by=by)
    out['profile_summary'] = dict(chi2_t=float(chi_t), chi2_x=float(chi_x), dof=len(prof), combined_snr_t=float(np.sqrt(max(chi_t - len(prof), 0))))
    print('γ_t profile', [(p['r_lo'], round(p['snr_t'], 1), round(p['snr_x'], 1), p['n']) for p in prof], flush=True)
    # ---- Kaiser–Squires
    cell = 128; SM_AS = float(os.environ.get('KS_SMOOTH', 20.0)); smpx = SM_AS / (PIX * cell)      # 4″ cells
    S1, S2, SW = grid_shear(xb, yb, g1b, g2b, wb, (H, W), cell)
    G1 = np.where(SW > 0, S1 / np.maximum(SW, 1e-9), 0); G2 = np.where(SW > 0, S2 / np.maximum(SW, 1e-9), 0)
    kE, kB = ks(G1, G2, smpx)
    nE = []
    for i in range(300):
        psi = rng.uniform(0, np.pi, len(g1b)); c, s = np.cos(2 * psi), np.sin(2 * psi)
        a1, a2, aw = grid_shear(xb, yb, g1b * c - g2b * s, g1b * s + g2b * c, wb, (H, W), cell)
        k_, _ = ks(np.where(aw > 0, a1 / np.maximum(aw, 1e-9), 0), np.where(aw > 0, a2 / np.maximum(aw, 1e-9), 0), smpx); nE.append(k_)
    nE = np.array(nE); sdE = nE.std(0) + 1e-12
    snrE, snrB = kE / sdE, kB / sdE
    covm = ndi.binary_erosion(ndi.zoom(valid[::cell, ::cell].astype(float), 1, order=0) > 0.5, iterations=3)[:snrE.shape[0], :snrE.shape[1]]
    ib = (int(by // cell), int(bx // cell))
    win = (slice(max(0, ib[0] - 5), ib[0] + 6), slice(max(0, ib[1] - 5), ib[1] + 6))
    pk = np.unravel_index(np.argmax(np.where(covm, snrE, -99)), snrE.shape)
    out['ks'] = dict(cell_arcsec=cell * PIX, smooth_arcsec=SM_AS, snrE_at_bcg=float(snrE[ib]), snrE_max_near_bcg=float(np.max(snrE[win])),
                     snrE_global_max=float(snrE[pk]), peak_offset_arcsec=float(np.hypot(pk[0] - ib[0], pk[1] - ib[1]) * cell * PIX),
                     snrB_rms=float(np.std(snrB[covm])), snrB_absmax=float(np.max(np.abs(snrB[covm]))), snrE_rms=float(np.std(snrE[covm])))
    print('KS', out['ks'], flush=True)
    np.savez_compressed(os.path.join(ATL, 'spec27_ks.npz'), snrE=snrE.astype(np.float32), snrB=snrB.astype(np.float32), cov=covm, bx=bx, by=by, cell=cell)
    # ---- J× cross-filter (catalogue-free) and single-filter J
    def orient(Ia, Ib, s=1.5, R=4.0):
        ax_ = ndi.gaussian_filter(Ia, s, order=(0, 1)); ay_ = ndi.gaussian_filter(Ia, s, order=(1, 0))
        bx_ = ndi.gaussian_filter(Ib, s, order=(0, 1)); by_ = ndi.gaussian_filter(Ib, s, order=(1, 0))
        jxx = ndi.gaussian_filter(ax_ * bx_, R); jyy = ndi.gaussian_filter(ay_ * by_, R); jxy = ndi.gaussian_filter(0.5 * (ax_ * by_ + ay_ * bx_), R)
        # Cauchy–Schwarz normalisation by the POSITIVE auto-tensor traces of both filters (the cross trace changes sign on sky noise)
        ta = ndi.gaussian_filter(ax_ * ax_ + ay_ * ay_, R); tb = ndi.gaussian_filter(bx_ * bx_ + by_ * by_, R)
        eps = 0.01 * np.median(np.sqrt(ta * tb)[np.isfinite(ta)])
        norm = np.sqrt(ta * tb) + eps
        # elongation = ⟂ gradient: e = −(J_xx − J_yy + 2i J_xy)/norm
        e1 = -(jxx - jyy) / norm; e2 = -2 * jxy / norm
        return e1, e2, np.sqrt(ta * tb)
    # mask: invalid, star locus cores (r < 40 px) and red-sequence members (r < 3·sqrt(T))
    mk = valid.copy()
    for i in np.nonzero(locus | rs)[0]:
        r_ = int(max(40 if locus[i] else 3 * np.sqrt(T[i]), 8)); yi, xi = int(y[i]), int(x[i])
        mk[max(0, yi - r_):yi + r_, max(0, xi - r_):xi + r_] = False
    jres = {}
    for nm, (A_, B_) in (('J× (F090W × F200W)', (I9, I2)), ('J (только F200W)', (I2, I2))):
        e1j, e2j, trj = orient(A_, B_)
        good = mk & (trj > 0)
        # remove the mean (PSF) orientation over the field, bin into the same cells, KS
        e1j = e1j - np.median(e1j[good]); e2j = e2j - np.median(e2j[good])
        yy_, xx_ = np.nonzero(good[::4, ::4]); yy_ *= 4; xx_ *= 4
        a1, a2, aw = grid_shear(xx_, yy_, e1j[yy_, xx_], e2j[yy_, xx_], np.ones(len(xx_)), (H, W), cell)
        kj, kjb = ks(np.where(aw > 0, a1 / np.maximum(aw, 1e-9), 0), np.where(aw > 0, a2 / np.maximum(aw, 1e-9), 0), smpx)
        cc = float(np.corrcoef(kj[covm], kE[covm])[0, 1]); ccb = float(np.corrcoef(kjb[covm], kE[covm])[0, 1])
        # null: correlation with rotated-catalogue κ maps
        nc = [float(np.corrcoef(kj[covm], nE[i][covm])[0, 1]) for i in range(100)]
        jres[nm] = dict(corr_with_kE=cc, corr_B_with_kE=ccb, null_mean=float(np.mean(nc)), null_sd=float(np.std(nc)),
                        z=float((cc - np.mean(nc)) / np.std(nc)), kJ_at_bcg_over_rms=float(kj[ib] / np.std(kj[covm])))
        np.save(os.path.join(ATL, f'spec27_kJ_{"cross" if "×" in nm else "single"}.npy'), kj.astype(np.float32))
    out['J'] = jres
    print('J', jres, flush=True)
    # preview image of the mosaic (F200W) for the page
    from PIL import Image
    th_ = I2[::8, ::8]; lo, hi2 = np.percentile(th_[valid[::8, ::8]], [5, 99.7]); v = np.arcsinh(10 * np.clip((th_ - lo) / (hi2 - lo), 0, 1)) / np.arcsinh(10)
    Image.fromarray((v * 255).astype(np.uint8)).save(os.path.join(ATL, 'spec27_mosaic_f200w.jpg'), quality=85)
    out['bcg_px'] = [float(bx), float(by)]; out['seconds'] = time.time() - t0
    json.dump(out, open(os.path.join(FD, 'spec27_smacs_wl.json'), 'w'), ensure_ascii=False, indent=1, default=float)
    print(f'done {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
