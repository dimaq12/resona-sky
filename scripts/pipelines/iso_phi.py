"""Tile-free, rotation-invariant Φ₁ field (SPEC_24 part 1).

Per pixel: K = 5·len(sigmas) Gaussian-jet features (gx, gy, σ·hxx, √2·σ·hxy, σ·hyy per scale), each scale
AGC-normalised by its local energy (Gaussian window R0) plus a noise floor. The (gx,gy) pair rotates as a
vector and (hxx, √2hxy, hyy) as a symmetric tensor, both orthogonally, so Tr C and Tr C² are SO(2)-invariant.

  C(y,x)  = G_R * (f fᵀ)  [- G_R*f G_R*fᵀ  if centered]
  Φ_iso   = (Tr C)² / Tr(C²)
  E(y,x)  = Σ_m G_R*‖f_m‖² / expected noise energy  (raw, before AGC; = 1 on pure noise)
"""
import numpy as np
from scipy import ndimage as ndi

SIGMAS = (1.2, 2.4, 4.8, 9.6)


def jets(img, s):
    gx = ndi.gaussian_filter(img, s, order=(0, 1)) * s
    gy = ndi.gaussian_filter(img, s, order=(1, 0)) * s
    hxx = ndi.gaussian_filter(img, s, order=(0, 2)) * s * s
    hyy = ndi.gaussian_filter(img, s, order=(2, 0)) * s * s
    hxy = ndi.gaussian_filter(img, s, order=(1, 1)) * s * s
    return np.stack([gx, gy, hxx, np.sqrt(2) * hxy, hyy])


_NOISE = {}


def noise_energy(s):
    """Expected ‖jet‖² per scale for unit white noise (measured once on a 512² noise field)."""
    if s not in _NOISE:
        n = np.random.default_rng(1).standard_normal((512, 512))
        _NOISE[s] = float((jets(n, s)[:, 64:-64, 64:-64] ** 2).sum(0).mean())
    return _NOISE[s]


def iso_phi(img, sigma_noise, sigmas=SIGMAS, R=12.0, R0=None, centered=True, eps_k=1.0):
    img = np.asarray(img, float)
    R0 = R0 or 2 * R
    F, E, En = [], 0.0, 0.0
    for s in sigmas:
        f = jets(img, s); e2 = (f ** 2).sum(0)
        nE = noise_energy(s) * sigma_noise ** 2
        E = E + ndi.gaussian_filter(e2, R); En += nE
        F.append(f / np.sqrt(ndi.gaussian_filter(e2, R0) + eps_k * nE))      # AGC with a noise floor
    F = np.concatenate(F); K = len(F)
    m = np.stack([ndi.gaussian_filter(F[a], R) for a in range(K)]) if centered else None
    tr = np.zeros(img.shape); tr2 = np.zeros(img.shape)
    for a in range(K):
        for b in range(a, K):
            c = ndi.gaussian_filter(F[a] * F[b], R)
            if centered:
                c = c - m[a] * m[b]
            if a == b:
                tr += c; tr2 += c * c
            else:
                tr2 += 2 * c * c
    return tr ** 2 / np.maximum(tr2, 1e-300), E / En


def structure_orientation(img, sigma_noise, s=1.5, R=6.0):
    """Tile-free orientation of local elongation: structure tensor J = G_R*(∇I∇Iᵀ).
    Elongation axis is ⟂ to the dominant gradient. Returns e1 = a·cos2θ, e2 = a·sin2θ, a (coherence) and the
    gradient energy over noise (to weight real structure only)."""
    gx = ndi.gaussian_filter(img, s, order=(0, 1)); gy = ndi.gaussian_filter(img, s, order=(1, 0))
    jxx = ndi.gaussian_filter(gx * gx, R); jyy = ndi.gaussian_filter(gy * gy, R); jxy = ndi.gaussian_filter(gx * gy, R)
    tr = jxx + jyy; a = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(tr, 1e-300)
    phi_g = 0.5 * np.arctan2(2 * jxy, jxx - jyy)            # dominant gradient direction
    th = phi_g + np.pi / 2                                    # elongation direction
    n = np.random.default_rng(2).standard_normal((256, 256))
    nx = ndi.gaussian_filter(n, s, order=(0, 1)); ny = ndi.gaussian_filter(n, s, order=(1, 0))
    en = float((nx ** 2 + ny ** 2)[32:-32, 32:-32].mean()) * sigma_noise ** 2
    return a * np.cos(2 * th), a * np.sin(2 * th), a, tr / en
