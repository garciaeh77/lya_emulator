"""
Run full Cobaya MCMC with sampled DDE template amplitude epsilon.

Usage:
    python dde_analysis/run_cobaya_epsilon_mcmc.py
"""

import os
import sys
import numpy as np
from cobaya.run import run as cobaya_run
from typing import Optional

# Ensure repo root is importable so Cobaya can locate dde_analysis.*
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from lyaemu.likelihood import LikelihoodClass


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
    os.path.join(REPO_ROOT, "dde_analysis", "results", "chains_dde_epsilon"),
)
COVMAT_DDE = os.environ.get(
    "COVMAT_DDE",
    os.path.join(REPO_ROOT, "dde_analysis", "results", "covmats", "simeon_plus_epsilon_15p.covmat"),
)
os.makedirs(OUTDIR, exist_ok=True)


def strip_saved_covmat(output_prefix: str) -> None:
    """Remove saved covmat references so resume uses checkpoint proposal state."""
    for suffix in (".updated.yaml", ".input.yaml"):
        path = output_prefix + suffix
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        new_lines = [ln for ln in lines if not ln.strip().startswith("covmat:")]
        if len(new_lines) != len(lines):
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(new_lines)
            print(f"Removed covmat entry from {path}")

    covmat_file = output_prefix + ".covmat"
    backup = covmat_file + ".resume_bak"
    if os.path.isfile(covmat_file) and not os.path.exists(backup):
        os.rename(covmat_file, backup)
        print(f"Renamed {covmat_file} -> {backup}")


def build_info():
    use_covmat = os.environ.get("USE_DDE_COVMAT", "0") == "1"
    output_suffix = os.environ.get("COBAYA_OUTPUT_SUFFIX", "ddeeps")
    burn_in = int(os.environ.get("COBAYA_BURN_IN", "2000"))
    max_samples = int(os.environ.get("COBAYA_MAX_SAMPLES", "80000"))
    rminus1_stop = float(os.environ.get("COBAYA_RMINUS1_STOP", "0.01"))
    include_emu = _env_bool("COBAYA_INCLUDE_EMU", True)
    hprior = _env_bool("COBAYA_HPRIOR", False)
    oprior = _env_bool("COBAYA_OPRIOR", False)
    bhprior = _env_bool("COBAYA_BHPRIOR", False)

    min_z = float(os.environ.get("COBAYA_MIN_Z", "2.2"))
    max_z = float(os.environ.get("COBAYA_MAX_Z", "4.6"))

    # Use baseline likelihood only to get parameter names/limits.
    lik = LikelihoodClass(
        basedir=BASEDIR,
        mean_flux="s",
        min_z=min_z,
        max_z=max_z,
        optimise_GP=True,
        traindir=TRAINDIR,
        data_corr=True,
        sdss="dr14",
    )
    pnames = lik.get_pnames()
    prange = lik.param_limits[:, 1] - lik.param_limits[:, 0]

    params = {
        pnames[i][0]: {
            "prior": {"min": float(lik.param_limits[i, 0]), "max": float(lik.param_limits[i, 1])},
            "proposal": float(prange[i] / 80.0),
            "latex": pnames[i][1],
        }
        for i in range(lik.ndim)
    }

    # Add sampled epsilon parameter.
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
        "min_z": min_z,
        "max_z": max_z,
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
    info = build_info()
    resume = os.environ.get("COBAYA_RESUME", "1") == "1"
    print("Starting Cobaya MCMC with sampled epsilon...")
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
    print(f"min_z={lik_cfg['min_z']}, max_z={lik_cfg['max_z']}")
    print(f"Resume mode: {resume}")
    if resume:
        strip_saved_covmat(info["output"])
    updated_info, sampler = cobaya_run(info, resume=resume)
    print("Done.")
    return updated_info, sampler


if __name__ == "__main__":
    main()

