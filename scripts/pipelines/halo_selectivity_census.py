"""SPEC_23 — source census, halo selectivity (Halo+ vs Halo−) and catalogue cross-ID.

Frames: Cosmic Cliffs (MIRI F770W), SMACS 0723 (NIRCam F090W, central 2400² crop), HST WFC3 F160W (HUDF).
Images and atlas maps come from forensic_atlas/atlas_{k}.npz (SPEC_22); WCS from the FITS headers.

Steps
  1. detect sources (scipy: background-subtracted, Gaussian-smoothed local maxima ≥ 5σ), keep the top ~200
  2. morphology passport (R50, R90, R90/R50, a/b, wing coherence G_coh, crowding, background structure)
  3. resona passport (centre tile + ring tiles at r=24 and r=48; atlas-map annulus 12–36 px)
  4. classify HALO+ / SPIKE-ONLY / DARK-HALO / QUIET
  5. catalogue cross-match: SIMBAD (Harvard mirror), NED, Gaia DR3 + 2MASS + AllWISE (IRSA TAP)
     — with an astrometric-offset solve and a shifted-catalogue false-match null
  6. statistics (Mann–Whitney, KS, ROC AUC), controlled injection experiment
Outputs: forensic/census_{k}.json, forensic/census_summary.json, forensic/catalog_cache/*.csv
"""
import os, sys, io, json, csv, time, warnings, urllib.request, urllib.parse
import numpy as np
from scipy import ndimage as ndi, stats
from astropy.io import fits
from astropy.wcs import WCS

HERE = os.path.dirname(os.path.abspath(__file__)); FD = os.path.join(HERE, 'forensic'); sys.path.insert(0, FD)
import atlas_compute as ac
import halo_probe as hp

ATL = os.path.join(HERE, 'forensic_atlas'); CACHE = os.path.join(FD, 'catalog_cache'); os.makedirs(CACHE, exist_ok=True)
warnings.filterwarnings('ignore')

FRAMES = {
    'cc':    dict(title='Cosmic Cliffs (NGC 3324), MIRI F770W', hdr=('data/jw02731_miri_f770w_i2d.fits', 'SCI'), off=(0, 0)),
    'smacs': dict(title='SMACS 0723, NIRCam F090W (центр 2400²)', hdr=('forensic/smacs_sci_header.fits', 0),
                  off=tuple(map(int, open(os.path.join(FD, 'smacs_crop.txt')).read().split(',')[:2]))),
    'hst':   dict(title='HUDF, HST WFC3 F160W', hdr=('HST_WFC3_F160W.fits', 'SCI'), off=(0, 0)),
}
NKEEP = 200


# ----------------------------------------------------------------------------- 1. detection
def background(img, valid):
    """Smooth local background: median of 32×32 blocks, cubic-upsampled."""
    H, W = img.shape; b = 32
    hb, wb = H // b, W // b
    blk = np.where(valid, img, np.nan)[:hb * b, :wb * b].reshape(hb, b, wb, b)
    med = np.nanmedian(blk, axis=(1, 3))
    med = np.where(np.isfinite(med), med, np.nanmedian(med))
    med = ndi.median_filter(med, 3)
    return ndi.zoom(med, (H / hb, W / wb), order=1)[:H, :W]


def detect(img, valid, nkeep=NKEEP):
    bg = background(img, valid)
    r = np.where(valid, img - bg, 0.0)
    d = np.diff(img, axis=1)[valid[:, 1:] & valid[:, :-1]]
    sig = float(np.median(np.abs(d - np.median(d))) / 0.6745 / np.sqrt(2))
    sm = ndi.gaussian_filter(r, 1.5)
    s_sm = float(np.median(np.abs(sm[valid] - np.median(sm[valid]))) / 0.6745)
    pk = (sm == ndi.maximum_filter(sm, 11)) & (sm > 5 * s_sm)
    # every 64-tile on the r=48 ring must be fully on valid data
    ok = ndi.binary_erosion(valid, np.ones((3, 3)), iterations=82, border_value=0)
    ys, xs = np.nonzero(pk & ok)
    snr = sm[ys, xs] / s_sm
    allpk = np.c_[ys, xs, snr]                                  # all detections (for crowding)
    o = np.argsort(-snr)[:nkeep]
    return bg, sig, s_sm, allpk, ys[o], xs[o], snr[o]


# ----------------------------------------------------------------------------- 2. morphology
def morphology(img, bg, sig, y, x, allpk, peak_snr):
    R = 60
    C = img[y - R:y + R + 1, x - R:x + R + 1].astype(float)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    # refine centre: flux-weighted 5×5 centroid
    c5 = np.clip(C[R - 2:R + 3, R - 2:R + 3] - np.median(C), 0, None)
    if c5.sum() > 0:
        dy = (c5 * yy[R - 2:R + 3, R - 2:R + 3]).sum() / c5.sum(); dx = (c5 * xx[R - 2:R + 3, R - 2:R + 3]).sum() / c5.sum()
    else:
        dy = dx = 0.0
    rr = np.hypot(yy - dy, xx - dx)
    ann = C[(rr >= 45) & (rr <= 60)]
    b0 = float(np.median(ann))
    v = C - b0
    edges = np.arange(0.5, 40.5, 0.5)
    cog = np.array([v[rr <= e].sum() for e in edges])
    F40 = cog[-1]
    out = dict(cy=float(y + dy), cx=float(x + dx), peak=float(C[R, R] - b0), peak_snr=float(peak_snr), Ftot=float(F40), bg=b0)
    if F40 <= 0:
        out.update(R50=np.nan, R90=np.nan, conc=np.nan, ab=np.nan, Gcoh=np.nan)
    else:
        cm = np.maximum.accumulate(cog)
        out['R50'] = float(edges[np.argmax(cm >= 0.5 * F40)]); out['R90'] = float(edges[np.argmax(cm >= 0.9 * F40)])
        out['conc'] = out['R90'] / out['R50']
        m = rr <= max(2 * out['R50'], 3)
        w = np.clip(v[m], 0, None)
        if w.sum() > 0:
            my, mx = (w * yy[m]).sum() / w.sum(), (w * xx[m]).sum() / w.sum()
            cyy = (w * (yy[m] - my) ** 2).sum(); cxx = (w * (xx[m] - mx) ** 2).sum(); cxy = (w * (yy[m] - my) * (xx[m] - mx)).sum()
            l = np.linalg.eigvalsh(np.array([[cyy, cxy], [cxy, cxx]]) / w.sum())
            out['ab'] = float(np.sqrt(l[1] / max(l[0], 1e-9)))
        else:
            out['ab'] = np.nan
        # wing coherence: share of annulus (8–32 px) variance explained by radial profile + plane
        a = (rr >= 8) & (rr <= 32)
        va = v[a]; ri = np.round(rr[a]).astype(int)
        prof = np.bincount(ri, va) / np.maximum(np.bincount(ri), 1)
        res = va - prof[ri]
        A = np.c_[np.ones(a.sum()), yy[a], xx[a]]; res = res - A @ np.linalg.lstsq(A, res, rcond=None)[0]
        out['Gcoh'] = float(1 - res.var() / max(va.var(), 1e-300))
    out['wing_snr'] = float(np.mean(v[(rr >= 12) & (rr <= 36)]) / sig)          # mean wing level in noise units
    # crowding: other detections within 45 px that are ≥ 20 % of this source's significance
    d = np.hypot(allpk[:, 0] - y, allpk[:, 1] - x)
    nb = (d > 3) & (d <= 45) & (allpk[:, 2] >= 0.2 * peak_snr)
    out['n_nb'] = int(nb.sum())
    out['nb_ratio'] = float(allpk[(d > 3) & (d <= 45), 2].sum() / peak_snr)      # neighbours' significance / own
    bl = ndi.gaussian_filter(C, 4)[R - 32:R + 33, R - 32:R + 33]
    out['bg_struct'] = float(np.std(bl[np.hypot(*np.mgrid[-32:33, -32:33]) > 12]) / sig)
    return out


# ----------------------------------------------------------------------------- 3. resona passport
def map_lookup(M, y, x):
    a = np.clip(np.round((y - M['ys'][0]) / M['stride']).astype(int), 0, len(M['ys']) - 1)
    b = np.clip(np.round((x - M['xs'][0]) / M['stride']).astype(int), 0, len(M['xs']) - 1)
    return M['pr'][a, b], M['spike'][a, b]


def resona_passport(img, M, cy, cx, q20):
    p = hp.passport(img, cy, cx, ring=24) or {}
    p48 = hp.passport(img, cy, cx, ring=48) or {}
    p['pr_h48'] = p48.get('pr_h', np.nan); p['spike_h48'] = p48.get('spike_h', np.nan)
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False); rs = np.arange(12, 37, 4)
    Y = (cy + np.outer(rs, np.sin(t))).ravel(); X = (cx + np.outer(rs, np.cos(t))).ravel()
    pr, sp = map_lookup(M, Y, X)
    ok = np.isfinite(pr)
    p['map_pr_ann'] = float(np.median(pr[ok])) if ok.any() else np.nan
    p['map_sp_ann'] = float(np.median(sp[ok])) if ok.any() else np.nan
    p['lit_frac'] = float(np.mean((pr[ok] <= q20) & (sp[ok] >= 10))) if ok.any() else np.nan   # emerald layer coverage
    return p


def classify(s, q25, q50, f_med):
    lit = s['map_pr_ann'] <= q25 and s['map_sp_ann'] >= 10
    if lit:
        return 'HALO+' if s['Ftot'] >= f_med else 'DARK-HALO'
    if s.get('spike_c', 0) >= 10 and s['map_pr_ann'] > q50:
        return 'SPIKE-ONLY'
    return 'QUIET'


# ----------------------------------------------------------------------------- 5. catalogues
def tap(url, q, fmt='csv'):
    par = dict(request='doQuery', lang='adql', format=fmt, query=q) if 'simbad' in url else dict(REQUEST='doQuery', LANG='ADQL', FORMAT=fmt, QUERY=q)
    data = urllib.parse.urlencode(par).encode()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers={'User-Agent': 'resona-census/1.0'}), timeout=180) as r:
                txt = r.read().decode('utf-8', 'replace')
            if txt.lstrip().startswith('<'):
                raise IOError('non-CSV answer: ' + txt[:120])
            return list(csv.DictReader(io.StringIO(txt)))
        except Exception as e:
            err = e; time.sleep(3 + 5 * attempt)
    raise err


CATS = {
    'simbad': ('https://simbad.harvard.edu/simbad/sim-tap/sync',
               "SELECT TOP 50000 main_id, ra, dec, otype, rvz_redshift, morph_type, sp_type FROM basic "
               "WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {r}))=1"),
    'ned': ('https://ned.ipac.caltech.edu/tap/sync',
            "SELECT TOP 50000 prefname, ra, dec, prefphytype, z, zflag FROM objdir "
            "WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {r}))=1"),
    'gaia': ('https://irsa.ipac.caltech.edu/TAP/sync',
             "SELECT source_id, ra, dec, phot_g_mean_mag, parallax, parallax_over_error, pmra, pmdec, ruwe, "
             "classprob_dsc_combmod_star, classprob_dsc_combmod_galaxy, classprob_dsc_combmod_quasar FROM gaia_dr3_source "
             "WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {r}))=1"),
    '2mass': ('https://irsa.ipac.caltech.edu/TAP/sync',
              "SELECT designation, ra, dec, j_m, h_m, k_m FROM fp_psc "
              "WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {r}))=1"),
    'allwise': ('https://irsa.ipac.caltech.edu/TAP/sync',
                "SELECT designation, ra, dec, w1mpro, w2mpro, w3mpro, w4mpro FROM allwise_p3as_psd "
                "WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {r}))=1"),
}


def catalogue(k, name, ra, dec, r):
    path = os.path.join(CACHE, f'{k}_{name}.csv')
    if os.path.exists(path):
        return list(csv.DictReader(open(path)))
    url, q = CATS[name]
    rows = tap(url, q.format(ra=ra, dec=dec, r=r))
    if rows:
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    else:
        open(path, 'w').write('ra,dec\n')
    return rows


def sep_arcsec(ra1, de1, ra2, de2):
    return np.hypot((ra1 - ra2) * np.cos(np.radians(de1)), de1 - de2) * 3600


def nearest(ra, dec, cra, cdec):
    if len(cra) == 0:
        return np.full(len(ra), -1), np.full(len(ra), np.inf)
    idx = np.empty(len(ra), int); d = np.empty(len(ra))
    for i in range(len(ra)):
        s = sep_arcsec(ra[i], dec[i], cra, cdec); j = int(np.argmin(s)); idx[i] = j; d[i] = s[j]
    return idx, d


def solve_offset(ra, dec, cra, cdec, rmax=2.0):
    """Median (ΔRA·cosδ, ΔDec) of nearest pairs within rmax″ — the frame's absolute astrometric offset."""
    i, d = nearest(ra, dec, cra, cdec); m = d < rmax
    if m.sum() < 5:
        return 0.0, 0.0, int(m.sum())
    dra = np.median((cra[i[m]] - ra[m]) * np.cos(np.radians(dec[m]))) * 3600
    dde = np.median((cdec[i[m]] - dec[m])) * 3600
    return float(dra), float(dde), int(m.sum())


# ----------------------------------------------------------------------------- 6. statistics
def auc(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    u, p = stats.mannwhitneyu(a, b, alternative='two-sided')
    return float(u / (len(a) * len(b))), float(p)


FEATS = [('R50', 'R50, px'), ('R90', 'R90, px'), ('conc', 'R90/R50'), ('ab', 'вытянутость a/b'), ('Gcoh', 'когерентность крыла'),
         ('wing_snr', 'крыло r 12–36, σ'), ('peak_snr', 'пик, σ'), ('Ftot', 'поток'), ('n_nb', 'соседей ≤45 px'),
         ('nb_ratio', 'соседи/источник'), ('bg_struct', 'структура фона, σ'), ('pr_c', 'Φ₁ центр'), ('l12_c', 'λ1/λ2 центр'),
         ('nm_c', 'мод над шумом (центр)'), ('spike_c', 'энергия/шум (центр)'), ('pr_h', 'Φ₁ кольцо r=24'), ('pr_h48', 'Φ₁ кольцо r=48'),
         ('l12_h', 'λ1/λ2 кольцо')]


def injection_experiment(img, sig, seed=0):
    """Ground truth on real sky: inject PSF-like sources into an empty SMACS patch and read the ring Φ₁."""
    rng = np.random.default_rng(seed)
    # find an empty 256² patch (lowest local std of the smoothed image)
    H, W = img.shape; best = None
    for _ in range(400):
        y, x = rng.integers(100, H - 356), rng.integers(100, W - 356)
        P = img[y:y + 256, x:x + 256]
        s = np.percentile(ndi.gaussian_filter(P, 1.5), 99.9)
        if best is None or s < best[0]:
            best = (s, y, x)
    _, y0, x0 = best; P0 = img[y0:y0 + 256, x0:x0 + 256].astype(float)
    yy, xx = np.mgrid[:256, :256]; r = np.hypot(yy - 128, xx - 128)
    rows = []

    def put(P, cy, cx, amp, s): return P + amp * sig * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
    for amp in (5, 10, 20, 50, 100, 300, 1000):
        cases = {
            'изолированная точка (σ=1.2)': put(P0, 128, 128, amp, 1.2),
            'диск с крылом (σ=1.2 + exp h=12)': put(P0, 128, 128, amp, 1.2) + 0.05 * amp * sig * np.exp(-r / 12),
            'точка + сосед той же яркости в 20 px': put(put(P0, 128, 128, amp, 1.2), 128, 148, amp, 1.2),
            'точка + 3 слабых соседа (0.3×) в 15–30 px': put(put(put(put(P0, 128, 128, amp, 1.2), 110, 140, .3 * amp, 1.2), 150, 118, .3 * amp, 1.2), 140, 155, .3 * amp, 1.2),
            'точка на градиенте фона (5σ на 64 px)': put(P0, 128, 128, amp, 1.2) + 5 * sig * (xx - 128) / 64,
        }
        for nm, P in cases.items():
            p = hp.passport(P, 128, 128, ring=24)
            rows.append(dict(case=nm, amp=amp, pr_c=p['pr_c'], pr_h=p['pr_h'], spike_h=p['spike_h'], nm_c=p['nm_c'], l12_c=p['l12_c']))
    return dict(patch=[int(y0), int(x0)], rows=rows)


# ----------------------------------------------------------------------------- main
def run_frame(k):
    cfg = FRAMES[k]
    M = dict(np.load(os.path.join(ATL, f'atlas_{k}.npz'))); img = M['img'].astype(float)
    valid = np.isfinite(img) & (img != 0); img = np.where(np.isfinite(img), img, 0.0)
    hp_ = os.path.join(HERE, cfg['hdr'][0])
    hdr = fits.Header.fromfile(hp_) if k == 'smacs' else fits.getheader(hp_, cfg['hdr'][1]); w = WCS(hdr)
    y0, x0 = cfg['off']
    pr_ok = M['pr'][np.isfinite(M['pr'])]
    q20, q25, q50 = (float(np.percentile(pr_ok, q)) for q in (20, 25, 50))
    t = time.time()
    bg, sig, s_sm, allpk, ys, xs, snr = detect(img, valid)
    src = []
    for y, x, s in zip(ys, xs, snr):
        m = morphology(img, bg, sig, int(y), int(x), allpk, s)
        p = resona_passport(img, M, m['cy'], m['cx'], q20)
        if not p or 'pr_c' not in p:
            continue
        m.update(p); src.append(m)
    f_med = float(np.median([s['Ftot'] for s in src]))
    for i, s in enumerate(src):
        s['id'] = i + 1; s['cls'] = classify(s, q25, q50, f_med)
        ra, dec = w.pixel_to_world_values(s['cx'] + x0, s['cy'] + y0); s['ra'] = float(ra); s['dec'] = float(dec)
    print(f'{k}: {len(allpk)} peaks ≥5σ, kept {len(src)}; classes',
          {c: sum(s["cls"] == c for s in src) for c in ('HALO+', 'SPIKE-ONLY', 'DARK-HALO', 'QUIET')}, f'{time.time()-t:.0f}s', flush=True)

    # ---- catalogues
    H, W = img.shape
    cra, cde = w.pixel_to_world_values(x0 + W / 2, y0 + H / 2)
    cr, cd = w.pixel_to_world_values(np.array([0, W, 0, W]) + x0, np.array([0, 0, H, H]) + y0)
    rad = float(np.max(sep_arcsec(np.array(cr), np.array(cd), cra, cde)) / 3600) * 1.02
    cats = {}
    for name in ('simbad', 'ned', 'gaia', '2mass', 'allwise'):
        try:
            rows = catalogue(k, name, float(cra), float(cde), rad)
            rows = [r for r in rows if r.get('ra') not in (None, '')]
            rr = np.array([float(r['ra']) for r in rows]); dd = np.array([float(r['dec']) for r in rows])
            # keep only catalogue entries that fall on valid image pixels
            px, py = w.world_to_pixel_values(rr, dd); px = px - x0; py = py - y0
            inb = (px >= 0) & (py >= 0) & (px < W - 1) & (py < H - 1)
            inb[inb] &= valid[py[inb].astype(int), px[inb].astype(int)]
            cats[name] = ([rows[i] for i in np.nonzero(inb)[0]], rr[inb], dd[inb])
            print(f'   {name}: {len(rows)} in cone, {inb.sum()} on image', flush=True)
        except Exception as e:
            print(f'   {name}: FAILED {e}', flush=True); cats[name] = ([], np.array([]), np.array([]))
    ra = np.array([s['ra'] for s in src]); de = np.array([s['dec'] for s in src])
    # astrometric offset: solve on the densest positional catalogue that is on the image
    ref = max(('gaia', 'ned', 'simbad'), key=lambda n: len(cats[n][1]))
    dra, dde, npair = solve_offset(ra, de, cats[ref][1], cats[ref][2])
    ra_c = ra + dra / 3600 / np.cos(np.radians(de)); de_c = de + dde / 3600
    pix = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600)
    match_stats = dict(offset_arcsec=[round(dra, 3), round(dde, 3)], offset_ref=ref, offset_pairs=npair, pix=pix)
    for name, (rows, cr_, cd_) in cats.items():
        i, d = nearest(ra_c, de_c, cr_, cd_)
        # false-match null: shift the catalogue by 10–30″ in 8 directions and rematch
        dnull = []
        for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            for sh in (10, 20, 30):
                dnull.append(nearest(ra_c, de_c, cr_ + sh * np.cos(ang) / 3600 / np.cos(np.radians(cd_)), cd_ + sh * np.sin(ang) / 3600)[1])
        dnull = np.array(dnull)
        # largest match radius whose expected false-ID share stays ≤ 10 %
        rmatch, best = 0.1, None
        for r_ in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
            m_, n_ = int((d < r_).sum()), float((dnull < r_).sum(1).mean())
            if m_ > 0 and n_ / m_ <= 0.10:
                rmatch, best = r_, (m_, n_)
        hit = (d < rmatch) if best is not None else np.zeros(len(d), bool)   # no radius with ≤10 % false IDs → catalogue unusable here
        nm_ = float((dnull < rmatch).sum(1).mean())
        match_stats[name] = dict(on_image=len(rows), rmatch=rmatch, matched=int(hit.sum()), null_mean=round(nm_, 2),
                                 false_share=round(nm_ / max(hit.sum(), 1), 3), usable=best is not None)
        for j, s in enumerate(src):
            if hit[j]:
                r = rows[i[j]]; s.setdefault('cat', {})[name] = {**{kk: vv for kk, vv in r.items() if vv not in ('', None)}, 'sep': round(float(d[j]), 3)}
    print('   match:', json.dumps(match_stats, ensure_ascii=False), flush=True)
    for s in src:
        s['who'], s['otype'], s['z'] = who_is(s.get('cat', {}))
    return dict(key=k, title=cfg['title'], q20=q20, q25=q25, q50=q50, f_med=f_med, sigma=sig, n_peaks=int(len(allpk)),
                match=match_stats, sources=src, W=W, H=H)


OTYPE = {'G': 'галактика', 'GiC': 'галактика в скоплении', 'LeG': 'линзированное изображение галактики', 'LeI': 'линзированное изображение',
         'BCG': 'ярчайшая галактика скопления (BCG)', 'ClG': 'скопление галактик', '*': 'звезда', 'Y*O': 'молодой звёздный объект (YSO)',
         'Y*?': 'кандидат в YSO', 'TT*': 'звезда типа T Тельца', 'Or*': 'переменная типа Ориона', 'pr*': 'протозвезда', 'IR': 'ИК-источник',
         'NIR': 'источник в ближнем ИК', 'MIR': 'источник в среднем ИК', 'X': 'рентгеновский источник', 'EmG': 'галактика с эмиссией',
         'QSO': 'квазар', 'AGN': 'активное ядро', 'HH': 'объект Хербига–Аро', 'smm': 'субмм-источник', 'rG': 'радиогалактика',
         'SFG': 'звездообразующая галактика', 'G_Lens': 'линзированная галактика (NED)', 'PofG': 'часть галактики (узел)', 'GlC': 'шаровое скопление (кандидат)',
         'MoC': 'молекулярное облако', 'LP?': 'кандидат в долгопериодическую переменную', 'GGroup': 'группа галактик', 'C?G': 'кандидат в галактику скопления',
         'Galaxy': 'галактика', 'G?': 'кандидат в галактику', 'IrS': 'ИК-источник', 'UvS': 'УФ-источник', 'RadioS': 'радиоисточник', 'XrayS': 'рентгеновский источник', 'Em*': 'звезда с эмиссией', 'PM*': 'звезда с большим собственным движением',
         'HII': 'область HII', 'Rad': 'радиоисточник', 'gLS': 'гравлинзированная система', 'grv': 'гравлинза', 'mul': 'кратный объект',
         'LSB': 'галактика низкой поверхностной яркости', 'GrG': 'группа галактик', '?': 'неклассифицированный', 'UV': 'УФ-источник'}


def who_is(cat):
    """Best name / type / z from the matches (SIMBAD name first, NED for z, Gaia for stars)."""
    name = otype = None; z = None
    if 'simbad' in cat:
        name = cat['simbad'].get('main_id'); ot = cat['simbad'].get('otype', '')
        otype = OTYPE.get(ot, ot) if ot else None
        if cat['simbad'].get('rvz_redshift'):
            z = float(cat['simbad']['rvz_redshift'])
    if 'ned' in cat:
        name = name or cat['ned'].get('prefname')
        if cat['ned'].get('z'):
            z = float(cat['ned']['z']) if z is None else z
        if not otype and cat['ned'].get('prefphytype'):
            otype = OTYPE.get(cat['ned']['prefphytype'], cat['ned']['prefphytype'])
    if 'gaia' in cat:
        g = cat['gaia']; name = name or f"Gaia DR3 {g['source_id']}"
        plx = float(g.get('parallax') or 'nan'); poe = float(g.get('parallax_over_error') or 'nan')
        pst = float(g.get('classprob_dsc_combmod_star') or 'nan')
        if not otype:
            otype = 'звезда (Gaia, параллакс значим)' if poe >= 5 else ('звезда? (Gaia DSC)' if pst >= 0.5 else 'источник Gaia')
    if not name and '2mass' in cat:
        name = '2MASS J' + cat['2mass']['designation']; otype = otype or 'ИК-источник 2MASS'
    if not name and 'allwise' in cat:
        name = 'WISEA ' + cat['allwise']['designation']; otype = otype or 'ИК-источник WISE'
    return name, otype, z


def compare(frames):
    out = {}
    pool = {'HALO+': [], 'SPIKE-ONLY': []}
    for F in frames:
        res = {}
        a = [s for s in F['sources'] if s['cls'] == 'HALO+']; b = [s for s in F['sources'] if s['cls'] == 'SPIKE-ONLY']
        pool['HALO+'] += a; pool['SPIKE-ONLY'] += b
        for f, lbl in FEATS:
            A = [s.get(f, np.nan) for s in a]; B = [s.get(f, np.nan) for s in b]
            u, p = auc(A, B)
            res[f] = dict(label=lbl, med_halo=float(np.nanmedian(A)) if A else np.nan, med_spike=float(np.nanmedian(B)) if B else np.nan, auc=u, p=p)
        out[F['key']] = dict(n_halo=len(a), n_spike=len(b), feats=res)
    return out


def logit_cv(X, y, k=5, seed=0):
    """k-fold CV AUC of an L2 logistic regression on standardised features (pure numpy/scipy)."""
    from scipy.optimize import minimize
    X = np.asarray(X, float); y = np.asarray(y, float); n = len(y)
    idx = np.random.default_rng(seed).permutation(n); sc = np.empty(n)
    for f in range(k):
        te = idx[f::k]; tr = np.setdiff1d(idx, te)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12; A = np.c_[np.ones(len(tr)), (X[tr] - mu) / sd]
        L = lambda w: np.sum(np.logaddexp(0, A @ w) - y[tr] * (A @ w)) + 0.5 * np.sum(w[1:] ** 2)
        w = minimize(L, np.zeros(A.shape[1]), method='L-BFGS-B').x
        sc[te] = np.c_[np.ones(len(te)), (X[te] - mu) / sd] @ w
    return auc(sc[y == 1], sc[y == 0])[0]


def lit_analysis(frames):
    """Which source property decides whether the emerald halo lights up? (all detected sources, lit = HALO+ or DARK-HALO)"""
    out = {}
    for F in frames:
        S = [s for s in F['sources'] if np.isfinite(s.get('R50', np.nan)) and s['Ftot'] > 0]
        y = np.array([s['cls'] in ('HALO+', 'DARK-HALO') for s in S], int)
        res = dict(n=len(S), n_lit=int(y.sum()), feats={}, models={})
        for f, lbl in FEATS:
            v = np.array([s.get(f, np.nan) for s in S], float)
            u, p = auc(v[y == 1], v[y == 0]); res['feats'][f] = dict(label=lbl, med_lit=float(np.nanmedian(v[y == 1])) if y.any() else None,
                                                                     med_unlit=float(np.nanmedian(v[y == 0])) if (y == 0).any() else None, auc=u, p=p)
        lg = lambda f: np.log10(np.clip(np.array([s[f] for s in S], float), 1e-3, None))
        cols = dict(snr=lg('peak_snr'), flux=lg('Ftot'), R50=lg('R50'), conc=np.array([s['conc'] for s in S]), ab=np.array([s['ab'] for s in S]),
                    crowd=np.array([s['n_nb'] for s in S], float), bgs=lg('bg_struct'), wing=np.sign(lg('wing_snr')) * 0 + np.array([s['wing_snr'] for s in S]))
        if 3 <= y.sum() <= len(y) - 3:
            for nm, keys in (('только яркость (пик S/N)', ['snr']), ('только размер (R50, R90/R50)', ['R50', 'conc']),
                             ('только скученность + фон', ['crowd', 'bgs']), ('яркость + размер', ['snr', 'R50', 'conc']),
                             ('всё вместе', ['snr', 'flux', 'R50', 'conc', 'ab', 'crowd', 'bgs'])):
                X = np.c_[tuple(np.nan_to_num(cols[k_]) for k_ in keys)]
                res['models'][nm] = logit_cv(X, y)
        # lit share vs peak S/N bins
        snr = np.array([s['peak_snr'] for s in S]); bins = [5, 20, 50, 100, 200, 500, 1e9]
        res['by_snr'] = [dict(lo=bins[i], hi=bins[i + 1], n=int(((snr >= bins[i]) & (snr < bins[i + 1])).sum()),
                              lit=float(y[(snr >= bins[i]) & (snr < bins[i + 1])].mean()) if ((snr >= bins[i]) & (snr < bins[i + 1])).any() else None)
                         for i in range(len(bins) - 1)]
        out[F['key']] = res
    return out


def lit_radius(frames):
    """Radial extent of the emerald layer around lit sources vs source size: is the halo the source or the 64-px tile footprint?"""
    out = {}
    for F in frames:
        M = dict(np.load(os.path.join(ATL, f'atlas_{F["key"]}.npz')))
        lit = [s for s in F['sources'] if s['cls'] in ('HALO+', 'DARK-HALO') and np.isfinite(s.get('R50', np.nan))]
        R, r50, snr = [], [], []
        t = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        for s in lit:
            ext = 0
            for r in range(4, 120, 4):
                pr, sp = map_lookup(M, s['cy'] + r * np.sin(t), s['cx'] + r * np.cos(t))
                if np.nanmean((pr <= F['q20']) & (sp >= 10)) < 0.5: break
                ext = r
            R.append(ext); r50.append(s['R50']); snr.append(s['peak_snr'])
        R = np.array(R, float)
        out[F['key']] = dict(n=len(R), median_extent=float(np.median(R)) if len(R) else None,
                             rho_R50=float(stats.spearmanr(R, r50)[0]) if len(R) > 5 else None,
                             rho_snr=float(stats.spearmanr(R, snr)[0]) if len(R) > 5 else None)
    return out


def type_table(frames):
    rows = {}
    for F in frames:
        for s in F['sources']:
            if not s.get('otype'):
                continue
            t = s['otype']; rows.setdefault((F['key'], t), {'HALO+': 0, 'SPIKE-ONLY': 0, 'DARK-HALO': 0, 'QUIET': 0})[s['cls']] += 1
    return [dict(frame=k, otype=t, **v) for (k, t), v in sorted(rows.items(), key=lambda kv: -sum(kv[1].values()))]


def jsonable(o):
    if isinstance(o, dict): return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else round(float(o), 5)
    if isinstance(o, (np.integer,)): return int(o)
    return o


if __name__ == '__main__':
    keys = sys.argv[1:] or ['cc', 'smacs', 'hst']
    frames = []
    for k in keys:
        F = run_frame(k); frames.append(F)
        json.dump(jsonable(F), open(os.path.join(FD, f'census_{k}.json'), 'w'), ensure_ascii=False)
    S = dict(compare=compare(frames), lit=lit_analysis(frames), lit_radius=lit_radius(frames), types=type_table(frames))
    sm = dict(np.load(os.path.join(ATL, 'atlas_smacs.npz')))
    S['injection'] = injection_experiment(sm['img'].astype(float), next(F['sigma'] for F in frames if F['key'] == 'smacs') if any(F['key'] == 'smacs' for F in frames) else ac.tile_noise(sm['img'][:64, :64]))
    json.dump(jsonable(S), open(os.path.join(FD, 'census_summary.json'), 'w'), ensure_ascii=False, indent=1)
    for k, v in S['compare'].items():
        print(f'== {k}: HALO+ {v["n_halo"]} vs SPIKE-ONLY {v["n_spike"]}')
        for f, r in sorted(v['feats'].items(), key=lambda kv: -abs((kv[1]['auc'] or .5) - .5) if kv[1]['auc'] == kv[1]['auc'] else 0):
            print(f'   {r["label"]:28s} med {r["med_halo"]:10.3g} vs {r["med_spike"]:10.3g}  AUC {r["auc"]:.2f}  p {r["p"]:.2g}')
    for k, v in S['lit'].items():
        print(f'== {k}: lit {v["n_lit"]}/{v["n"]}; CV-AUC models', {m: round(a, 2) for m, a in v['models'].items()})
        print('   lit share by peak S/N:', [(b['lo'], b['n'], None if b['lit'] is None else round(b['lit'], 2)) for b in v['by_snr']])
        for f, r in sorted(v['feats'].items(), key=lambda kv: -abs((kv[1]['auc'] if kv[1]['auc'] == kv[1]['auc'] and kv[1]['auc'] is not None else .5) - .5))[:7]:
            print(f'   {r["label"]:28s} lit {r["med_lit"]:10.3g} vs unlit {r["med_unlit"]:10.3g}  AUC {r["auc"]:.2f}  p {r["p"]:.2g}')
    print('== lit radius', S['lit_radius'])
    print('== types'); [print('  ', t) for t in S['types'][:25]]
    print('== injection (SMACS empty sky)')
    for r in S['injection']['rows']:
        print(f'   {r["case"]:44s} amp {r["amp"]:5d}σ  Φ₁ c {r["pr_c"]:5.2f} ring {r["pr_h"]:5.2f}  E/noise ring {r["spike_h"]:9.1f}')
