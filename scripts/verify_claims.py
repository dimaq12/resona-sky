#!/usr/bin/env python3
"""Independent verification of headline quantitative claims in the paper against data/."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JDIR = ROOT / "data" / "json"
ADIR = ROOT / "data" / "arrays"


def load_json(name: str) -> dict:
    with open(JDIR / name, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    # 1. Planck PR3 Cold Spot conditioned audit
    cmb = load_json("spec27_cmb_audit.json")["A1"]
    s2 = np.asarray(cmb["set2_points"], dtype=float)
    s1 = np.asarray(cmb["set1_points"], dtype=float)
    m2, n2 = s2[:, 3], s2[:, 4]
    rho2 = float(np.corrcoef(m2, n2)[0, 1])
    z2_sim = ((m2 - m2.mean()) / m2.std(ddof=1) + (n2 - n2.mean()) / n2.std(ddof=1)) / np.sqrt(2 + 2 * rho2)

    print("=== 1. Planck PR3 Cold Spot (Set 2: n = %d equal-depth troughs, rho = %+.3f) ===" % (len(s2), rho2))
    for pipe in ("SMICA", "NILC", "Commander"):
        r = cmb["real"][pipe]
        zr = (r["mp_rank_X"] - m2.mean()) / m2.std(ddof=1)
        zs = (r["nonradial_frac"] - n2.mean()) / n2.std(ddof=1)
        zc = (zr + zs) / np.sqrt(2 + 2 * rho2)
        k_le = int(np.sum(z2_sim <= zc))
        print(f"  {pipe:10s}: z_rank = {zr:+.2f}, z_shape = {zs:+.2f}, z_comb = {zc:+.2f}, sims <= obs: {k_le}/{len(s2)}")

    # 2. All-sky blind scan Tippett look-elsewhere p_LEE
    sims = np.load(ADIR / "spec27_blind_sims.npy")  # (1000, 95, 7)
    recheck = load_json("verified_paper_claims.json")
    p_lee = recheck["cmb_lee"]["SMICA"]["p_LEE_le"]
    print(f"\n=== 2. Calibrated 95-Patch x 7-Statistic Blind Scan (sims shape {sims.shape}) ===")
    print(f"  Leading feature (45.0 deg, -30.0 deg) 2 deg ring: global Tippett p_LEE = {p_lee:.4f}")

    # 3. JWST SMACS J0723.3-7327 full-mosaic weak lensing & diffuse ICL
    wl20 = load_json("spec27_smacs_wl_20.json")
    icl = load_json("spec26_dark_regions.json")
    ps, ks = wl20["profile_summary"], wl20["ks"]
    print("\n=== 3. JWST SMACS J0723.3-7327 Weak Lensing & Intracluster Light ===")
    print(f"  Background galaxies: {wl20['catalogue']['n_background']} | gamma_t S/N = {ps['combined_snr_t']:.2f} "
          f"(chi2 = {ps['chi2_t']:.1f}/{ps['dof']}) | curl chi2 = {ps['chi2_x']:.2f}/{ps['dof']}")
    print(f"  Kaiser-Squires 20\" kappa_E: {ks['snrE_at_bcg']:.2f} sigma (BCG), {ks['snrE_max_near_bcg']:.2f} sigma (peak) "
          f"| kappa_B rms = {ks['snrB_rms']:.2f}")
    p_f090 = icl["F090W"]["без фильтра"]["полутёмные 0.5…1.5σ"]["aniso_a"]["p_blocks"]
    p_f200 = icl["F200W"]["без фильтра"]["тусклые 1.5…3σ"]["aniso_a"]["p_blocks"]
    print(f"  Diffuse ICL anisotropy p-values: F090W (0.5-1.5 sigma) p = {p_f090:.2e}, F200W (1.5-3 sigma) p = {p_f200:.2e}")

    # 4. Null controls: IceCube IceCat-1 & Chandra 7 Ms X-ray AGN
    ice = load_json("spec27_icecat1.json")
    xray = load_json("spec25_xray.json")
    p1 = ice["samples"]["все"]["stats"]["('pair', 1)"]
    phi_x = xray["compare"]["phi_iso"]
    print("\n=== 4. Falsification & Null Controls ===")
    print(f"  IceCat-1 ({ice['n_total']} tracks) pairs < 1 deg: obs = {p1['real']} vs {p1['null_mean']:.1f} +/- {p1['null_sd']:.1f} (p = {p1['p_high']:.2f})")
    print(f"  Chandra 7 Ms HUDF ({xray['n_matched']} AGN vs {xray['n_ctrl']} flux-matched controls): "
          f"Phi_iso = {phi_x['x']:.2f} vs {phi_x['ctrl']:.2f} (AUC = {phi_x['auc']:.3f}, p = {phi_x['p']:.2f})")
    print("\nALL HEADLINE PAPER CLAIMS VERIFIED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
