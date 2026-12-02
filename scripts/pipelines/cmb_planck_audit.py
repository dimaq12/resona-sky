"""SPEC_27 track A — CMB to a science-grade null.

* 4 CMB maps (SMICA no-SZ, NILC, Commander, WMAP ILC) + HFI 100/143/217 for the frequency audit
* common 1° beam, nside 256, Planck common mask (+|b|<20° for WMAP), DIFFUSIVE INPAINTING of masked pixels before map2alm
* N = 1000 Gaussian skies: synfast(C_ℓ of the inpainted SMICA map), the same mask + inpainting applied to every sim
* A1: conditioned (amplitude-matched) null for the Cold Spot: deepest minimum per sky (set 1) and all minima with
      T5 within ±12 µK of the real one (set 2); patch statistics incl. non-radial residual fraction
* A2: blind search over the ~95 extragalactic 20° patches, p_glob per statistic and a global look-elsewhere p over
      all 7 statistics; frequency audit (100/143/217, SMICA/NILC/Commander/WMAP, differences) of the flagged points
Run on hp:  NPROC=30 python cmb_science_grade_audit.py
"""
import os, sys, json, time, warnings
import multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); FD = os.path.join(HERE, 'forensic'); ATL = os.path.join(HERE, 'forensic_atlas')
sys.path.insert(0, FD); sys.path.insert(0, HERE)
warnings.filterwarnings('ignore')
import healpy as hp
import invisible_neutrino_cmb_hunt as inv          # sky_patch, patch_stats, ring_stats, angsep
DATA = os.path.expanduser('~/forensic/data')
NSIDE, LMAX, FWHM = 256, 600, 1.0
NSIM = int(os.environ.get('NSIM', 1000)); NPROC = int(os.environ.get('NPROC', 30))
COLD = (209.0, -57.0)
STATS7 = ['phi', 'var', 'pr64', 'mp_rank_X', 'weyl64', 2.0, 5.0]
MAPS = {'SMICA': ('planck_smica_nosz_2048.fits', 1.0), 'NILC': ('planck_nilc_2048.fits', 1.0), 'Commander': ('planck_commander_2048.fits', 1.0),
        'WMAP': ('wmap_ilc_9yr_v5.fits', 1e-3), 'HFI100': ('hfi100.fits', 1.0), 'HFI143': ('hfi143.fits', 1.0), 'HFI217': ('hfi217.fits', 1.0)}


def neighbours(nside):
    nb = hp.get_all_neighbours(nside, np.arange(hp.nside2npix(nside))).T     # (npix, 8), -1 where absent
    return nb


NB = None


def inpaint(m, bad, iters=500):
    """Diffusive inpainting: masked pixels repeatedly replaced by the mean of their HEALPix neighbours."""
    global NB
    if NB is None: NB = neighbours(NSIDE)
    x = m.copy(); x[bad] = np.mean(m[~bad])
    idx = np.nonzero(bad)[0]; nb = NB[idx]; ok = nb >= 0; nbz = np.where(ok, nb, 0)
    for _ in range(iters):
        new = (x[nbz] * ok).sum(1) / np.maximum(ok.sum(1), 1)
        d = np.abs(new - x[idx]).max(); x[idx] = new
        if d < 1e-7 * max(np.abs(m[~bad]).std(), 1e-30): break
    return x


def load_map(name):
    fn, scale = MAPS[name]
    m = hp.read_map(os.path.join(DATA, fn), field=0) * scale
    nside_in = hp.get_nside(m)
    m = hp.smoothing(m, fwhm=np.radians(FWHM), lmax=min(3 * nside_in - 1, 2 * LMAX))
    return hp.ud_grade(m, NSIDE)


def load_mask(wmap=False):
    mk = hp.ud_grade(hp.read_map(os.path.join(DATA, 'planck_common_mask_2048.fits')), NSIDE) > 0.9
    if wmap:
        th, ph = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE))); b = 90 - np.degrees(th); mk &= np.abs(b) >= 20
    return mk


def t5_map(m):
    """mean temperature in a 5° disc: map → alm × top-hat window → map (fast exact convolution)."""
    R = np.radians(5.0); l = np.arange(LMAX + 1); x = np.cos(R)
    # top-hat window W_ℓ = [P_{ℓ-1}(x) − P_{ℓ+1}(x)] / ((2ℓ+1)(1 − x))
    from scipy.special import eval_legendre
    W = np.ones(LMAX + 1)
    for ll in range(1, LMAX + 1): W[ll] = (eval_legendre(ll - 1, x) - eval_legendre(ll + 1, x)) / ((2 * ll + 1) * (1 - x))
    alm = hp.map2alm(m, lmax=LMAX); return hp.alm2map(hp.almxfl(alm, W), NSIDE, lmax=LMAX)


def cold_candidates(m, mask, n_sep=15.0):
    """local minima of T5 on |b| ≥ 30°, unmasked, ≥ n_sep apart (greedy)."""
    T = t5_map(m); low = hp.ud_grade(T, 64); mk = hp.ud_grade(mask.astype(float), 64) > 0.9
    th, ph = hp.pix2ang(64, np.arange(low.size)); b = 90 - np.degrees(th)
    good = mk & (np.abs(b) >= 30); order = np.argsort(np.where(good, low, np.inf)); out = []
    for p in order[:400]:
        if not good[p]: break
        l0, b0 = np.degrees(ph[p]), b[p]
        if all(inv.angsep(l0, b0, q[0], q[1]) >= n_sep for q in out): out.append((float(l0), float(b0), float(low[p])))
        if len(out) >= 25: break
    return out


def cold_patch(m, l0, b0):
    """40°×40° patch statistics around a cold spot, incl. axisymmetry (non-radial residual) and pr64 of the residual."""
    import atlas_compute as ac
    T, _, _ = inv.sky_patch(m, l0, b0, 40.0, 384)
    st, P = inv.patch_stats(T, 40.0 / 384)
    n = 384; yy, xx = np.mgrid[:n, :n] - (n - 1) / 2; r = np.hypot(yy, xx) * 40.0 / 384
    out = dict(T5=float(T[r <= 5].mean()), var20=float(T[r <= 10].var()), var40=float(T.var()), phi_centre=float(np.median(P[r <= 5])),
               phi_40=float(np.median(P[r <= 10])), pr64=st['pr64'], mp_rank_X=st['mp_rank_X'], weyl64=st['weyl64'], rie_top3=st['rie_top3'])
    ri = np.round(r / (40.0 / 384)).astype(int); prof = np.bincount(ri.ravel(), T.ravel()) / np.maximum(np.bincount(ri.ravel()), 1)
    res = T - prof[ri]; inner = r <= 12
    out['nonradial_frac'] = float((res[inner] ** 2).sum() / max((T[inner] - T[inner].mean()) ** 2, 1e-300).sum()) if False else \
        float((res[inner] ** 2).sum() / max(((T[inner] - T[inner].mean()) ** 2).sum(), 1e-300))
    c = slice(n // 4, 3 * n // 4); X, Cv = ac.tile_cov(res[c, c] / max(res.std(), 1e-30)); e = np.clip(np.linalg.eigvalsh(Cv), 0, None)
    out['pr64_residual'] = float(e.sum() ** 2 / (e ** 2).sum())
    return out


_G = {}


def sim_job(seed):
    rng_seed = 10_000 + seed
    np.random.seed(rng_seed)
    m = hp.synfast(_G['cl'], NSIDE, lmax=LMAX, new=True)
    m = inpaint(m * 1.0, ~_G['mask'])
    blind = []
    for (l0, b0) in _G['centres']:
        T, _, _ = inv.sky_patch(m, l0, b0, 20.0, 192); s, _ = inv.patch_stats(T, 20.0 / 192); s.update(inv.ring_stats(T, 20.0 / 192, (2.0, 5.0)))
        blind.append([s[k] for k in STATS7])
    cands = cold_candidates(m, _G['mask'])
    deepest = cands[0]
    t5r = _G['t5_real']
    set1 = cold_patch(m, deepest[0], deepest[1]); set1.update(l=deepest[0], b=deepest[1])
    set2 = []
    for (l0, b0, t) in cands:
        if abs(t - t5r) <= 3 * 12e-6:           # coarse pre-filter on the nside-64 T5, exact window below
            cp = cold_patch(m, l0, b0)
            if abs(cp['T5'] - t5r) <= 12e-6: cp.update(l=l0, b=b0); set2.append(cp)
    return seed, np.array(blind, float), set1, set2


def main():
    t0 = time.time()
    mask = load_mask()
    maps = {}
    for nm in ('SMICA', 'NILC', 'Commander', 'WMAP'):
        mk = load_mask(wmap=(nm == 'WMAP'))
        maps[nm] = inpaint(load_map(nm), ~mk)
    print(f'maps loaded + inpainted {time.time()-t0:.0f}s', flush=True)
    sm = maps['SMICA']
    cl_inp = hp.anafast(sm, lmax=LMAX)
    cl_full = hp.anafast(load_map('SMICA'), lmax=LMAX)
    # simulation C_ℓ: inpainted map at ℓ < 50 (galactic residual removed), the unmasked full map at ℓ ≥ 50
    # (inpainting edges add spurious power where the 1° beam has suppressed the sky: ×8 at ℓ=400)
    cl_sim = np.where(np.arange(LMAX + 1) < 50, cl_inp, cl_full)
    cl_msk = hp.anafast(np.where(mask, sm, 0), lmax=LMAX) / mask.mean()
    l = np.arange(LMAX + 1); agree = float(np.median(np.abs(cl_inp[2:201] / cl_msk[2:201] - 1)))
    agree_sim = float(np.median(np.abs(cl_sim[2:201] / cl_msk[2:201] - 1)))
    print(f'C_ℓ (ℓ 2–200) inpainted vs masked/f_sky: median |ratio−1| = {agree:.3f}; simulation C_ℓ vs masked/f_sky: {agree_sim:.3f}', flush=True)
    # patch centres (as SPEC_25)
    th, ph = hp.pix2ang(4, np.arange(hp.nside2npix(4))); L, B = np.degrees(ph), 90 - np.degrees(th)
    centres = []
    for l0, b0 in zip(L, B):
        if abs(b0) < 30: continue
        mk, _, _ = inv.sky_patch(mask.astype(float), l0, b0, 20.0, 48)
        if (mk < 0.5).mean() <= 0.3: centres.append((float(l0), float(b0)))
    real_cold = {nm: cold_patch(m, *COLD) for nm, m in maps.items()}
    t5_real = real_cold['SMICA']['T5']
    print('real Cold Spot', {k: round(v['T5'] * 1e6, 1) for k, v in real_cold.items()}, 'µK', flush=True)
    real_blind = {}
    for nm, m in maps.items():
        rows = []
        for (l0, b0) in centres:
            T, _, _ = inv.sky_patch(m, l0, b0, 20.0, 192); s, _ = inv.patch_stats(T, 20.0 / 192); s.update(inv.ring_stats(T, 20.0 / 192, (2.0, 5.0)))
            rows.append([s[k] for k in STATS7])
        real_blind[nm] = np.array(rows, float)
    _G.update(cl=cl_sim, mask=mask, centres=centres, t5_real=t5_real)
    BL = np.zeros((NSIM, len(centres), len(STATS7))); S1 = [None] * NSIM; S2 = []
    with mp.get_context('fork').Pool(NPROC) as pool:
        for k, (seed, bl, s1, s2) in enumerate(pool.imap_unordered(sim_job, range(NSIM))):
            BL[seed] = bl; S1[seed] = s1; S2 += s2
            if k % 100 == 0: print(f'  sims {k}/{NSIM} {time.time()-t0:.0f}s', flush=True)
    np.save(os.path.join(FD, 'spec27_blind_sims.npy'), BL)
    # ---- A1 conditioned null
    keys = ['T5', 'var20', 'var40', 'phi_centre', 'phi_40', 'pr64', 'mp_rank_X', 'weyl64', 'rie_top3', 'nonradial_frac', 'pr64_residual']
    A1 = dict(t5_real_uK=t5_real * 1e6, n_set1=len(S1), n_set2=len(S2), real=real_cold, cond={})
    for setname, S in (('set1_deepest', S1), ('set2_matched', S2)):
        A1['cond'][setname] = {}
        for k in keys:
            v = np.array([s[k] for s in S], float); v = v[np.isfinite(v)]
            A1['cond'][setname][k] = {nm: dict(real=rc[k], z=float((rc[k] - v.mean()) / v.std()), p_low=float((np.sum(v <= rc[k]) + 1) / (len(v) + 1)),
                                           p_high=float((np.sum(v >= rc[k]) + 1) / (len(v) + 1))) for nm, rc in real_cold.items()}
            A1['cond'][setname][k]['null'] = dict(mean=float(v.mean()), sd=float(v.std()))
    A1['set1_points'] = [[s['T5'], s['pr64'], s['phi_centre'], s['mp_rank_X'], s['nonradial_frac']] for s in S1]
    A1['set2_points'] = [[s['T5'], s['pr64'], s['phi_centre'], s['mp_rank_X'], s['nonradial_frac']] for s in S2]
    # ---- A2 blind + look-elsewhere
    mu, sd = BL.mean(0), BL.std(0)                          # (patch, stat)
    Zs = (BL - mu) / sd; maxz_stat = np.abs(Zs).max(1)      # (sim, stat)
    maxz_all = maxz_stat.max(1)
    A2 = dict(centres=centres, stats=[str(s) for s in STATS7], maps={})
    for nm, R in real_blind.items():
        Z = (R - mu) / sd; out = {}
        for j, st in enumerate(STATS7):
            mz = float(np.abs(Z[:, j]).max()); i = int(np.abs(Z[:, j]).argmax())
            out[str(st)] = dict(max_abs_z=mz, at=centres[i], z_at=float(Z[i, j]),
                                p_glob_single=float((np.sum(maxz_stat[:, j] >= mz) + 1) / (NSIM + 1)),
                                top3=[dict(l=centres[q][0], b=centres[q][1], z=float(Z[q, j])) for q in np.argsort(-np.abs(Z[:, j]))[:3]])
        allmax = float(np.abs(Z).max())
        out['LEE'] = dict(max_abs_z_all=allmax, p_glob_LEE=float((np.sum(maxz_all >= allmax) + 1) / (NSIM + 1)))
        for pt in ((45.0, -30.0), (22.0, -66.0)):
            i = int(np.argmin([inv.angsep(pt[0], pt[1], c[0], c[1]) for c in centres]))
            out[f'point_{pt[0]:.0f}_{pt[1]:.0f}'] = {str(st): float(Z[i, j]) for j, st in enumerate(STATS7)}
            out[f'point_{pt[0]:.0f}_{pt[1]:.0f}']['p_glob_LEE_of_its_max'] = float((np.sum(maxz_all >= np.abs(Z[i]).max()) + 1) / (NSIM + 1))
        A2['maps'][nm] = out
    # ---- frequency audit of the flagged points
    freq = {}
    hfi = {}
    for nm in ('HFI100', 'HFI143', 'HFI217'):
        try: hfi[nm] = load_map(nm)
        except Exception as e: print('HFI load failed', nm, e)
    allm = dict(maps); allm.update(hfi)
    if 'HFI143' in hfi and 'HFI100' in hfi: allm['143−100'] = hfi['HFI143'] - hfi['HFI100']
    if 'HFI217' in hfi and 'HFI143' in hfi: allm['217−143'] = hfi['HFI217'] - hfi['HFI143']
    allm['SMICA−Commander'] = maps['SMICA'] - maps['Commander']
    pts = [(45.0, -30.0), (22.0, -66.0)] + [tuple(t[k] for k in ('l', 'b')) for t in A2['maps']['SMICA']['2.0']['top3'][:1]]
    for pt in pts:
        fr = {}
        for nm, m in allm.items():
            T, _, _ = inv.sky_patch(m, pt[0], pt[1], 20.0, 192); s, _ = inv.patch_stats(T, 20.0 / 192); s.update(inv.ring_stats(T, 20.0 / 192, (2.0, 5.0)))
            n = 192; yy, xx = np.mgrid[:n, :n] - (n - 1) / 2; r = np.hypot(yy, xx) * 20.0 / 192
            fr[nm] = dict(T_centre_uK=float(T[r <= 2].mean() * 1e6), rms_uK=float(T.std() * 1e6), ring2=s[2.0], ring5=s[5.0], phi=s['phi'], pr64=s['pr64'])
            if pt == (45.0, -30.0): np.save(os.path.join(ATL, f'spec27_freq_{nm.replace("−", "-")}.npy'), T.astype(np.float32))
        freq[f'{pt[0]:.0f},{pt[1]:.0f}'] = fr
    out = dict(cl_agreement=agree, n_sims=NSIM, n_patches=len(centres), A1=A1, A2=A2, freq=freq, seconds=time.time() - t0)
    json.dump(out, open(os.path.join(FD, 'spec27_cmb_audit.json'), 'w'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({'A1_set2_n': len(S2), 'A1': {s: {k: {m: round(v[m]['z'], 2) for m in ('SMICA', 'WMAP')} for k, v in d.items()} for s, d in A1['cond'].items()},
                      'A2_LEE': {m: A2['maps'][m]['LEE'] for m in A2['maps']}}, ensure_ascii=False, default=float), flush=True)
    print(f'done {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
