"""
LCDM (epsilon=0) Cobaya driver for min_z=2.6, max_z=4.0.

Separate file from run_cobaya_lcdm_epsilon0_mcmc_minz26.py so the
z<=4.6 LCDM jobs keep using the old driver and prefix.

Usage:
    python dde_analysis/run_cobaya_lcdm_epsilon0_mcmc_minz26_maxz40.py
"""

import os
import sys
from typing import Optional

from cobaya.run import run as cobaya_run
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from lyaemu.likelihood import LikelihoodClass

MIN_Z = float(os.environ.get("COBAYA_MIN_Z", "2.6"))
MAX_Z = float(os.environ.get("COBAYA_MAX_Z", "4.0"))
FORBIDDEN_SUFFIX = "endeavour_lcdm_12c_minz26_garza_boost"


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
    "COBAYA_OUTDIR_LCDM",
    os.path.join(REPO_ROOT, "dde_analysis", "results", "chains_lcdm_epsilon0"),
)
COVMAT_LCDM = os.environ.get(
    "COVMAT_LCDM",
    os.path.join(REPO_ROOT, "dde_analysis", "results", "covmats", "simeon_lcdm_14p.covmat"),
)
os.makedirs(OUTDIR, exist_ok=True)


def strip_saved_covmat(output_prefix: str) -> None:
    for suffix in (".updated.yaml", ".input.yaml"):
        path = output_prefix + suffix
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        strip_keys = ("covmat:", "garza_cov_boost:")
        new_lines = [ln for ln in lines if not ln.strip().startswith(strip_keys)]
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
    resume = os.environ.get("COBAYA_RESUME", "1") == "1"
    burn_in = int(os.environ.get("COBAYA_BURN_IN", "1000"))
    max_samples = int(os.environ.get("COBAYA_MAX_SAMPLES", "30000"))
    rminus1_stop = float(os.environ.get("COBAYA_RMINUS1_STOP", "0.02"))
    proposal_div = float(os.environ.get("COBAYA_PROPOSAL_DIV", "300.0"))
    use_covmat = os.environ.get("USE_SIMEON_COVMAT", "0") == "1" and not resume
    output_suffix = os.environ.get(
        "COBAYA_OUTPUT_SUFFIX", "endeavour_lcdm_12c_minz26_maxz40_garza_boost"
    )
    if output_suffix == FORBIDDEN_SUFFIX or "maxz40" not in output_suffix:
        raise RuntimeError(
            f"Refusing suffix {output_suffix!r}. This driver must write "
            "a *maxz40* prefix, not the z<=4.6 LCDM boost chain."
        )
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
    param_names = [p[0] for p in pnames]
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
            "proposal": float(prange[i] / proposal_div),
            "latex": pnames[i][1],
        }
        for i in range(lik.ndim)
    }

    bestfit_file = os.path.join(REPO_ROOT, "dde_analysis", "results", "bestfit_from_chains.txt")
    if os.path.exists(bestfit_file):
        bf = np.loadtxt(bestfit_file).reshape(-1)
        if bf.size >= len(param_names):
            for i, name in enumerate(param_names):
                params[name]["ref"] = float(bf[i])

    mcmc_cfg = {
        "burn_in": burn_in,
        "max_samples": max_samples,
        "Rminus1_stop": rminus1_stop,
        "learn_proposal": True,
        "output_every": "60s",
    }
    if use_covmat:
        mcmc_cfg["covmat"] = COVMAT_LCDM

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
        "output": os.path.join(OUTDIR, f"lcdm_epsilon0_{output_suffix}"),
    }
    return info


def main():
    info = build_info()
    resume = os.environ.get("COBAYA_RESUME", "1") == "1"
    print("Starting Cobaya MCMC with epsilon=0, z=2.6-4.0 LCDM...")
    print(f"Output prefix: {info['output']}")
    print(f"Sampler config: {info['sampler']['mcmc']}")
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
    print(f"Resume mode: {resume}")
    if resume:
        strip_saved_covmat(info["output"])
    updated_info, sampler = cobaya_run(info, resume=resume)
    print("Done.")
    return updated_info, sampler


if __name__ == "__main__":
    main()
