"""
Inflate BOSS DR14 covariance for k bins outside the Garza Union3 template support.

Garza common k range (template.py): [0.003000, 0.106481] s/km.
eBOSS DR14 k grid: 0.001084 – 0.019512 s/km (35 bins per z).

Only the four lowest eBOSS k bins fall below Garza k_min; there are no eBOSS
bins above Garza k_max. This module scales covariance rows/columns for those
bins by sqrt(boost_factor) so diagonal elements are multiplied by boost_factor.
"""

from __future__ import annotations

import os

import numpy as np

from lyaemu import lyman_data

GARZA_K_MIN = 0.003000
GARZA_K_MAX = 0.106481


def garza_noverlap_k_mask(kf: np.ndarray, garza_kmin: float = GARZA_K_MIN) -> np.ndarray:
    """True for eBOSS k bins below the Garza common k_min."""
    kf = np.asarray(kf)
    return kf < garza_kmin - 1e-12


def boost_garza_noverlap_covariance(
    cov: np.ndarray,
    kf: np.ndarray,
    nz: int,
    boost_factor: float = 1000.0,
    garza_kmin: float = GARZA_K_MIN,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (boosted_cov, global_mask) where global_mask marks flattened (z,k) indices.

    Scaling uses D @ cov @ D with D_ii = sqrt(boost_factor) on no-overlap bins so
    diagonal covariance elements are multiplied by boost_factor.
    """
    if boost_factor <= 0:
        raise ValueError("boost_factor must be positive")
    cov = np.array(cov, dtype=float, copy=True)
    kf = np.asarray(kf)
    nk = kf.size
    if cov.shape != (nz * nk, nz * nk):
        raise ValueError(f"Expected cov shape {(nz * nk, nz * nk)}, got {cov.shape}")

    k_mask = garza_noverlap_k_mask(kf, garza_kmin=garza_kmin)
    global_mask = np.zeros(nz * nk, dtype=bool)
    scale = np.ones(nz * nk, dtype=float)
    for zbin in range(nz):
        sl = slice(zbin * nk, (zbin + 1) * nk)
        global_mask[sl] = k_mask
        scale[sl] = np.where(k_mask, np.sqrt(boost_factor), 1.0)

    boosted = scale[:, None] * cov * scale[None, :]
    return boosted, global_mask


def load_boss_dr14_full_covariance() -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Load full 13×35 BOSS DR14 covariance in (km/s)^2 units."""
    boss = lyman_data.BOSSData()
    kf = boss.get_kf()
    z = boss.get_redshifts()
    cov = boss.get_covar()
    return cov, kf, z, boss.nz, boss.nk


def write_boosted_boss_covariance(
    outdir: str,
    boost_factor: float = 1000.0,
    garza_kmin: float = GARZA_K_MIN,
    prefix: str = "boss_dr14_garza_noverlap_boost",
) -> dict:
    """Build and write boosted full covariance plus metadata."""
    os.makedirs(outdir, exist_ok=True)
    cov, kf, z, nz, nk = load_boss_dr14_full_covariance()
    boosted, mask = boost_garza_noverlap_covariance(
        cov, kf, nz, boost_factor=boost_factor, garza_kmin=garza_kmin
    )

    tag = f"{prefix}{int(boost_factor)}"
    cov_path = os.path.join(outdir, f"{tag}_full.dat")
    meta_path = os.path.join(outdir, f"{tag}_metadata.txt")

    np.savetxt(cov_path, boosted)
    noverlap_k = kf[garza_noverlap_k_mask(kf, garza_kmin=garza_kmin)]

    with open(meta_path, "w", encoding="utf-8") as fh:
        fh.write("BOSS DR14 covariance with Garza no-overlap k-bin inflation\n")
        fh.write(f"boost_factor (diagonal): {boost_factor}\n")
        fh.write(f"Garza common k_min: {garza_kmin:.6f} s/km\n")
        fh.write(f"Garza common k_max: {GARZA_K_MAX:.6f} s/km\n")
        fh.write(f"eBOSS k range: {kf.min():.6f} – {kf.max():.6f} s/km\n")
        fh.write(f"eBOSS z bins: {z.min():.1f} – {z.max():.1f} (n={nz})\n")
        fh.write(f"nk per z: {nk}\n")
        fh.write(f"full covariance shape: {boosted.shape}\n")
        fh.write("\nNo-overlap eBOSS k bins (below Garza k_min):\n")
        for k in noverlap_k:
            fh.write(f"  {k:.6f} s/km\n")
        fh.write(
            f"\nScaled indices per z block: first {noverlap_k.size} k bins "
            f"(flattened count = {mask.sum()})\n"
        )
        fh.write(
            "Scaling: C' = D C D with D_ii = sqrt(boost_factor) on those bins\n"
        )
        fh.write(f"Output file: {cov_path}\n")

    return {
        "cov_path": cov_path,
        "meta_path": meta_path,
        "boost_factor": boost_factor,
        "noverlap_k": noverlap_k,
        "mask_count": int(mask.sum()),
        "shape": boosted.shape,
    }
