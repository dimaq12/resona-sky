"""H5 — a rotation-invariant, unit-free, edge-safe tile read built on resona 4.0.
Per 64×64 tile (fully valid, no masked pixels): Hann-windowed 8×8 sub-patches (stride 4)
→ covariance C (64×64).  Reads of C's spectrum, all scale-free:
  pr     participation ratio Φ₁ = (Σλ)²/Σλ²            (exact; SLQ cross-check)
  spike  energy of rie_clean-preserved eigenvalues above the MP edge / bulk energy
  weyl   cost.weyl_exponent of the sorted spectrum      (projective, shift/scale-invariant)
Checks: exact rot90 invariance, brightness-scale invariance, and class separation."""
import sys, os, glob, numpy as np, time
import resona
from resona import cost, free
from astropy.io import fits
from PIL import Image
from scipy.stats import ks_2samp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
HANN = np.outer(np.hanning(10)[1:-1], np.hanning(10)[1:-1])          # 8×8 Hann taper
def tile_feats(T):
    X = np.lib.stride_tricks.sliding_window_view(T, (8, 8))[::4, ::4].reshape(-1, 8, 8)
    X = (X - X.mean((1, 2), keepdims=True)) * HANN
    X = X.reshape(len(X), 64); n = len(X)
    C = X.T @ X / n
    ev = np.clip(np.linalg.eigvalsh(C), 0, None)
    if ev.sum() <= 0: return None
    q = 64 / n
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xi = free.rie_clean(ev, q)
    edge = np.median(ev) * (1 + np.sqrt(q)) ** 2                          # MP edge in bulk units
    spike = xi[ev > edge].sum() / max(xi[ev <= edge].sum(), 1e-300)
    pr = ev.sum() ** 2 / (ev ** 2).sum()
    try: w = cost.weyl_exponent(np.sort(ev)[np.sort(ev) > 0], k=2.0)[0]
    except Exception: w = np.nan
    return np.array([pr, spike, w]), C
def tiles(img, n, rng, valid):
    H, W = img.shape; out = []; tries = 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        i, j = rng.integers(0, H - 64), rng.integers(0, W - 64); T = img[i:i+64, j:j+64]
        if valid(T): out.append(T)
    return out
def load_fits(path):
    d = fits.getdata(path, 'SCI').astype(float); return d
srcs = {}
f090 = os.path.expanduser('~/forensic/data/jw02736-o001_t001_nircam_clear-f090w_i2d.fits')
if not os.path.exists(f090): f090 = os.path.join(ROOT, 'data', 'none')
cands = [('JWST SMACS F090W', f090), ('JWST MIRI Cosmic Cliffs', os.path.join(ROOT, 'data', 'jw02731_miri_f770w_i2d.fits')),
         ('HST WFC3 F160W', os.path.join(ROOT, 'HST_WFC3_F160W.fits'))]
for name, p in cands:
    if os.path.exists(p): srcs[name] = load_fits(p)
for p in sorted(glob.glob(os.path.join(ROOT, 'FromPhone', '*.jpg')))[:3]:
    srcs['phone ' + os.path.basename(p)[9:15]] = np.asarray(Image.open(p).convert('L'), float)
for p in sorted(glob.glob(os.path.join(ROOT, 'imgs', '*'))):
    srcs['camera ' + os.path.basename(p)] = np.asarray(Image.open(p).convert('L'), float)
rng = np.random.default_rng(11)
valid = lambda T: np.all(np.isfinite(T)) and np.all(T != 0) and T.std() > 0
res = {}; inv = []
for name, img in srcs.items():
    t0 = time.time(); F = []
    for T in tiles(img, 300, rng, valid):
        f, C = tile_feats(T); 
        if f is None: continue
        F.append(f)
        if len(inv) < 400:                                      # invariance checks on a subsample
            f2, _ = tile_feats(np.rot90(T)); f3, _ = tile_feats(37.0 * T + 5.0)
            inv.append([np.abs(f2 - f).max() / np.abs(f).max(), np.abs(f3 - f).max() / np.abs(f).max()])
    res[name] = np.array(F)
    # SLQ (matrix-free) vs exact participation ratio on the last tile
    s = resona.of(C, k=48, probes=16); slq_pr = s.effective_rank()
    print(f"{name:34s} n={len(F):3d}  PR {np.median(res[name][:,0]):6.2f}  spike {np.median(res[name][:,1]):8.3f}  weyl α {np.nanmedian(res[name][:,2]):6.3f}   [SLQ PR {slq_pr:.2f} vs exact {F[-1][0]:.2f}]  {time.time()-t0:.0f}s", flush=True)
inv = np.array(inv)
print(f"\ninvariance (max rel. change of the 3 reads): rot90 median {np.median(inv[:,0]):.1e} max {inv[:,0].max():.1e};  brightness 37·x+5: median {np.median(inv[:,1]):.1e} max {inv[:,1].max():.1e}")
names = list(res); print("\nKS p (PR) between sources:")
for a in range(len(names)):
    for b in range(a + 1, len(names)):
        pa = ks_2samp(res[names[a]][:,0], res[names[b]][:,0]).pvalue
        pw = ks_2samp(res[names[a]][:,2][np.isfinite(res[names[a]][:,2])], res[names[b]][:,2][np.isfinite(res[names[b]][:,2])]).pvalue
        print(f"  {names[a]:30s} vs {names[b]:30s}  PR p={pa:8.1e}  weyl p={pw:8.1e}")
np.savez(os.path.join(HERE, 'h5_results.npz'), **{k: v for k, v in res.items()})
