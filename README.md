# resona-sky — Matrix-Free Operator Spectroscopy Across Planck, JWST, Hubble, Chandra, and IceCube

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24752277.svg)](https://doi.org/10.5281/zenodo.24752277)
[![Preprint PDF](https://img.shields.io/badge/Preprint-ApJ%20PDF-b31b1b)](paper/resona_observational_audit_apj.pdf)
[![Engine: resona 5.0.4](https://img.shields.io/badge/engine-resona%205.0.4-007ec6)](https://pypi.org/project/resona/)
[![Observatories](https://img.shields.io/badge/data-Planck%20%C2%B7%20JWST%20%C2%B7%20HST%20%C2%B7%20Chandra%20%C2%B7%20IceCube-4b5563)](data/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Companion code, structured verification data, publication figures, and *Astrophysical Journal* (`AASTeX 6.3.1`) preprint source for:

> **Matrix-Free Operator Spectroscopy of Astronomical Maps and Catalogs: Calibration, Weak-Lensing and Intracluster-Light Validation on JWST SMACS J0723, and a Morphological Rank Audit of Planck PR3 and IceCube IceCat-1**  
> *Dmitry Sierikov* — [`paper/resona_observational_audit_apj.pdf`](paper/resona_observational_audit_apj.pdf)

---

## Summary of Observational Results & Falsification Controls

Every candidate signal is tested against matched physical null ensembles (1,000 masked and diffusively inpainted $\Lambda$CDM CMB skies, 1,000 random galaxy-orientation realizations, 174 random mosaic centers, and 1,000 declination-preserving right-ascension scrambles):

| Observatory / Dataset | Observable | Result | Null / Systematic Control |
|---|---|---|---|
| **Calibration (4 Cameras)** | 20-jet effective rank $\Phi_{\mathrm{iso}}$ & RIE tile spectrum | White noise `19.4` $\to$ Smartphone `15.9` $\to$ JWST sky `15.1` $\to$ HST HUDF `4.6` $\to$ JWST MIRI Cliffs `2.7` (`2364×` spike/bulk) | Eliminates `147%` raw-patch `rot90` jump & square Minkowski haloes (`0.655` $\to$ `0.214` vs `0.222` isotropic); separates JWST $m=6$ (`0.45`) vs HST $m=4$ (`0.27`) PSF harmonics |
| **JWST NIRCam (`SMACS J0723.3-7327`)** | Full-mosaic weak lensing (`4,316` background galaxies) | Tangential shear $\gamma_t$ $\mathrm{S/N} = 10.71$ ($\chi^2 = 123.7 / 9\,\mathrm{dof}$); Kaiser–Squires $\kappa_E = 11.1\sigma$ peak (`10.4σ` at BCG) | Curl $\gamma_\times$: $\chi^2 = 10.59 / 9\,\mathrm{dof}$ ($p = 0.31$); $\kappa_B$ $\mathrm{rms} = 1.34$; matches Finner et al. (2023, ApJ 953, 102; `12.2σ`) |
| **JWST NIRCam (`SMACS J0723.3-7327`)** | Diffuse Intracluster Light (`0.5–3σ` masked pixels) | Gradient anisotropy well vs outskirts: $p = 2.4\times 10^{-19}$ (`F090W`), $p = 2.0\times 10^{-26}$ (`F200W`) | Empty sky (`-1..0.5σ`) shear $z = -0.53$ ($p = 0.58$, Liouville conservation null) |
| **Planck PR3 (`SMICA`, `NILC`, `Commander`)** | Eridanus Cold Spot conditioned rank + circularity | Joint orthogonal score $z_{\mathrm{comb}} = -4.12$, $-4.06$, $-4.16$ ($\rho = -0.021$); `0`, `1`, `0` of `1,598` equal-depth troughs | Sign-agnostic 4-metric Mahalanobis $p = 0.0020\text{–}0.0056$ (`2.5–2.9σ`); open check invited on end-to-end FFP10/NPIPE anisotropic scan noise |
| **Planck PR3 (All-Sky Blind Scan)** | `95` extragalactic patches $\times$ `7` metrics | Compact achromatic $2^\circ$ ring at $(45^\circ, -30^\circ)$: rank-calibrated Tippett $p_{\mathrm{LEE}} = 0.034$ (`2.1σ` marginal) | Stable within `3%` across `100/143 GHz` & component maps; vanishes in `143-100 GHz` difference |
| **IceCube (`IceCat-1`, 348 tracks)** | High-energy neutrino clustering & 4FGL blazars | `12` pairs $< 1^\circ$ vs `10.7 ± 3.3` ($p = 0.39$, $z = +0.39$); Gold: `0` pairs ($p = 1.00$); 4FGL: $p = 0.95$ | Resolves `16` duplicate alias pairs & coordinate collisions present in raw SIMBAD queries |
| **Chandra 7 Ms + JWST/HST Deep Fields** | X-ray AGN flux-matched control & hemisphere isotropy | `29` AGN vs `87` brightness-matched HUDF galaxies: $\Phi_{\mathrm{iso}}$ $\mathrm{AUC} = 0.56$ ($p = 0.36$) | Opposite hemispheres `CEERS (+59°)` vs `HUDF (-54°)` match ($\Phi_{\mathrm{iso}} = 8.26$ vs $8.54$) |

---

## Repository Layout

```text
resona-sky/
├── paper/
│   ├── resona_observational_audit_apj.pdf   # Compiled two-column ApJ preprint (AASTeX 6.3.1)
│   ├── resona_observational_audit_apj.tex   # LaTeX manuscript source
│   ├── references.bib                       # Verified BibTeX bibliography (40 entries)
│   └── figs/                                # Vector PDF figures (fig1..fig5.pdf)
├── docs/                                    # Interactive web edition ("Sky Through resona")
│   ├── index.html                           # Self-contained HTML/SVG/JS visual showcase
│   └── img/                                 # Web showcase plots and 4-camera spectral cards
├── scripts/
│   ├── verify_claims.py                     # Re-verifies headline paper statistics from data/
│   ├── build_figures.py                     # Rebuilds paper/figs/fig1..fig5.pdf in ~5 seconds
│   └── pipelines/                           # Primary archival FITS / HEALPix / catalog scripts
│       ├── iso_phi.py                       # 20-component multi-scale Gaussian-jet operator
│       ├── calibration_ladder.py            # 4-camera RIE & invariance benchmark
│       ├── halo_selectivity_census.py       # 600-source Gaia/2MASS/AllWISE/SIMBAD/NED census
│       ├── smacs_full_weak_lensing.py       # NIRCam Bernstein-Jarvis + PSF + Kaiser-Squires
│       ├── smacs_diffuse_icl.py             # Masked diffuse Intracluster Light & Liouville test
│       ├── smacs_arcs_audit.py              # Strong-lensing multiple-image aperture check
│       ├── cmb_planck_audit.py              # Planck PR3 1,000-sky inpainted ensemble & scan
│       └── icecat1_neutrino_audit.py        # IceCat-1 RA-scramble & 4FGL cross-match audit
└── data/
    ├── json/                                # Structured JSON results & verified summaries
    ├── arrays/                              # Simulation tensors (.npy/.npz) for figure generation
    └── catalogs/                            # Official IceCat-1 alert catalog (348 tracks)
```

---

## Quick Reproduction

Install the open-source matrix-free spectral library [`resona`](https://github.com/dimaq12/resona) (`zero-SciPy`, pure NumPy + optional C99/GPU acceleration):

```bash
pip install resona==5.0.4 matplotlib pillow

# 1. Verify all headline paper numbers directly from cached tensors & JSONs:
python3 scripts/verify_claims.py

# 2. Regenerate all 5 vector PDF figures (paper/figs/fig1..fig5.pdf):
python3 scripts/build_figures.py
```

To recompile the manuscript PDF (requires TeX Live with `aastex631.cls`):

```bash
cd paper
pdflatex resona_observational_audit_apj
bibtex resona_observational_audit_apj
pdflatex resona_observational_audit_apj
pdflatex resona_observational_audit_apj
```

---

## Citation

If you use this analysis, figures, or verification datasets, please cite:

```bibtex
@dataset{Sierikov2026ResonaSky,
  author       = {Sierikov, Dmitry},
  title        = {{resona-sky: Matrix-Free Operator Spectroscopy of Astronomical Maps and Catalogs}},
  year         = {2026},
  version      = {1.0.1},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24752277},
  url          = {https://doi.org/10.5281/zenodo.24752277}
}
```
*(Zenodo Concept DOI tracking all versions: [`10.5281/zenodo.24752276`](https://doi.org/10.5281/zenodo.24752276); underlying `resona` engine concept DOI: [`10.5281/zenodo.20667850`](https://doi.org/10.5281/zenodo.20667850), v5.0.2/v5.0.4 library archive: [`10.5281/zenodo.24735154`](https://doi.org/10.5281/zenodo.24735154), v5.1.0: [`10.5281/zenodo.24787174`](https://doi.org/10.5281/zenodo.24787174).)*
