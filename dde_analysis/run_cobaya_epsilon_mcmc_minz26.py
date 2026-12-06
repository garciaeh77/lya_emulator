"""
Run Cobaya MCMC with sampled epsilon, min_z=2.6.

Dedicated driver for minz26 chains; does not modify run_cobaya_epsilon_mcmc.py.

Usage:
    python dde_analysis/run_cobaya_epsilon_mcmc_minz26.py
"""

import os
import sys
import numpy as np
from cobaya.run import run as cobaya_run
from typing import Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from lyaemu.likelihood import LikelihoodClass

MIN_Z = float(os.environ.get("COBAYA_MIN_Z", "2.6"))
MAX_Z = float(os.environ.get("COBAYA_MAX_Z", "4.6"))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float_or_none(name: str) -> Optional[float]:
    raw = os.environ.get(name)
    if raw is None or raw.strip().lower() in {"", "0", "none", "false", "off"}:
        return None
    return float(raw)


BASEDIR = os.environ.get("LYA_BASEDIR", os.path.join(REPO_ROOT, "dtau-48-48"))
TRAINDIR = os.environ.get("LYA_TRAINDIR", os.path.join(BASEDIR, "trained_mf"))
OUTDIR = os.environ.get(
    "COBAYA_OUTDIR_DDE",
    os.path.join(REPO_ROOT, "dde_analysis", "results", "chains_dde_epsilon_12"),
)
COVMAT_DDE = os.environ.get(
    "COVMAT_DDE",
    os.path.join(REPO_ROOT, "dde_analysis", "results", "covmats", "simeon_plus_epsilon_15p.covmat"),
)
os.makedirs(OUTDIR, exist_ok=True)


def strip_saved_covmat(output_prefix: str) -> None:
    """Remove saved covmat references so resume uses checkpoint proposal state."""
    strip_keys = ("covmat:", "garza_cov_boost:")
    for suffix in (".updated.yaml", ".input.yaml"):
        path = output_prefix + suffix
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        new_lines = [
            ln for ln in lines if not ln.strip().startswith(strip_keys)
        ]
        if len(new_lines) != len(lines):
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(new_lines)
            print(f"Stripped covmat/garza_cov_boost entries from {path}")

    covmat_file = output_prefix + ".covmat"
    backup = covmat_file + ".resume_bak"
    if os.path.isfile(covmat_file) and not os.path.exists(backup):
        os.rename(covmat_file, backup)
        print(f"Renamed {covmat_file} -> {backup}")


def build_info():
    resume = os.environ.get("COBAYA_RESUME", "1") == "1"
    use_covmat = os.environ.get("USE_DDE_COVMAT", "0") == "1" and not resume
    output_suffix = os.environ.get("COBAYA_OUTPUT_SUFFIX", "endeavour_ddeeps_12c_minz26")
    burn_in = int(os.environ.get("COBAYA_BURN_IN", "2000"))
    max_samples = int(os.environ.get("COBAYA_MAX_SAMPLES", "80000"))
    rminus1_stop = float(os.environ.get("COBAYA_RMINUS1_STOP", "0.01"))
    include_emu = _env_bool("COBAYA_INCLUDE_EMU", True)
    hprior = _env_bool("COBAYA_HPRIOR", False)
    oprior = _env_bool("COBAYA_OPRIOR", False)
    bhprior = _env_bool("COBAYA_BHPRIOR", False)

    lik = LikelihoodClass(
        basedir=BASEDIR,
        mean_flux="s",
        min_z=MIN_Z,
        max_z=MAX_Z,
        optimise_GP=True,
        traindir=TRAINDIR,
        data_corr=True,
        sdss="dr14",
    )
    pnames = lik.get_pnames()
    prange = lik.param_limits[:, 1] - lik.param_limits[:, 0]
    n_z = int(np.size(lik.zout))
    n_k = int(np.size(lik.kf))
    n_data = n_z * n_k
    expected_nz = int(round((MAX_Z - MIN_Z) / 0.2)) + 1
    print(f"Likelihood zout={np.round(lik.zout, 1).tolist()}")
    print(f"N_z={n_z}, n_k={n_k}, N_data={n_data}")
    if n_z != expected_nz:
        raise RuntimeError(
            f"Expected {expected_nz} redshift slices for min_z={MIN_Z:g}, "
            f"max_z={MAX_Z:g}, got {n_z}: {np.round(lik.zout, 1).tolist()}"
        )

    params = {
        pnames[i][0]: {
            "prior": {"min": float(lik.param_limits[i, 0]), "max": float(lik.param_limits[i, 1])},
            "proposal": float(prange[i] / 80.0),
            "latex": pnames[i][1],
        }
        for i in range(lik.ndim)
    }

    params["epsilon"] = {
        "prior": {"min": 0.0, "max": 2.0},
        "proposal": 0.03,
        "latex": r"\epsilon",
    }

    mcmc_cfg = {
        "burn_in": burn_in,
        "max_samples": max_samples,
        "Rminus1_stop": rminus1_stop,
        "learn_proposal": True,
        "output_every": "60s",
    }
    if use_covmat:
        mcmc_cfg["covmat"] = COVMAT_DDE

    lik_cfg = {
        "basedir": BASEDIR,
        "mean_flux": "s",
        "min_z": MIN_Z,
        "max_z": MAX_Z,
        "optimise_GP": True,
        "traindir": TRAINDIR,
        "data_corr": True,
        "sdss": "dr14",
        "include_emu": include_emu,
        "hprior": hprior,
        "oprior": oprior,
        "bhprior": bhprior,
        "epsilon": 0.0,
    }
    garza_cov_boost = _env_float_or_none("GARZA_COV_BOOST")
    if garza_cov_boost is not None:
        lik_cfg["garza_cov_boost"] = garza_cov_boost

    info = {
        "likelihood": {
            "dde_analysis.dde_cobaya_likelihood.CobayaDDELikelihoodClass": lik_cfg
        },
        "params": params,
        "sampler": {"mcmc": mcmc_cfg},
        "output": os.path.join(OUTDIR, f"dde_epsilon_{output_suffix}"),
    }
    return info


def main():
    resume = os.environ.get("COBAYA_RESUME", "1") == "1"
    # Cobaya strict check fails when likelihood class gained new optional keys
    # (e.g. garza_cov_boost) after the chain started. Safe to relax on resume.
    allow_changes = os.environ.get("COBAYA_ALLOW_CHANGES", "1" if resume else "0") == "1"
    output_suffix = os.environ.get("COBAYA_OUTPUT_SUFFIX", "endeavour_ddeeps_12c_minz26")
    output_prefix = os.path.join(OUTDIR, f"dde_epsilon_{output_suffix}")

    if resume:
        strip_saved_covmat(output_prefix)
        yaml_path = output_prefix + ".updated.yaml"
        if not os.path.isfile(yaml_path):
            yaml_path = output_prefix + ".input.yaml"
        if not os.path.isfile(yaml_path):
            raise FileNotFoundError(
                f"No Cobaya yaml found for resume at prefix {output_prefix}"
            )
        print("Starting Cobaya MCMC resume (min_z=2.6)...")
        print(f"Output prefix: {output_prefix}")
        print(f"Resume config: {yaml_path}")
        print(f"allow_changes={allow_changes}")
        updated_info, sampler = cobaya_run(
            yaml_path, resume=True, allow_changes=allow_changes
        )
        print("Done.")
        return updated_info, sampler

    info = build_info()
    print("Starting Cobaya MCMC with sampled epsilon (min_z=2.6)...")
    print(f"Output prefix: {info['output']}")
    if "covmat" in info["sampler"]["mcmc"]:
        print(f"Proposal covmat: {info['sampler']['mcmc']['covmat']}")
    else:
        print("Proposal covmat: disabled (learning proposal from scratch)")
    lik_cfg = info["likelihood"]["dde_analysis.dde_cobaya_likelihood.CobayaDDELikelihoodClass"]
    print(
        "Likelihood toggles: "
        f"include_emu={lik_cfg['include_emu']}, "
        f"hprior={lik_cfg['hprior']}, "
        f"oprior={lik_cfg['oprior']}, "
        f"bhprior={lik_cfg['bhprior']}, "
        f"garza_cov_boost={lik_cfg.get('garza_cov_boost')}"
    )
    print(f"min_z={MIN_Z}, max_z={MAX_Z}")
    print(f"Resume mode: False")
    updated_info, sampler = cobaya_run(info, resume=False)
    print("Done.")
    return updated_info, sampler


if __name__ == "__main__":
    main()
