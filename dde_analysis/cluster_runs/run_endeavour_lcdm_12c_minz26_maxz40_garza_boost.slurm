#!/bin/bash
# Boosted LCDM (epsilon=0), min_z=2.6, max_z=4.0
# Prefix: lcdm_epsilon0_endeavour_lcdm_12c_minz26_maxz40_garza_boost
#
# Matched to the running paper DDE job 7361364:
#   same z=2.6-4.0, GARZA_COV_BOOST=1000, include_emu=0
# Does not overwrite the z=2.6-4.6 LCDM boost (7307341).
# Proposal covmat: that z<=4.6 LCDM-boost .covmat.
#
# Fresh start:
#   sbatch dde_analysis/cluster_runs/run_endeavour_lcdm_12c_minz26_maxz40_garza_boost.slurm
#
# Resume:
#   sbatch --export=COBAYA_RESUME=1 \
#     dde_analysis/cluster_runs/run_endeavour_lcdm_12c_minz26_maxz40_garza_boost.slurm
#
#SBATCH --job-name=lcdm_z40_gb
#SBATCH --output=/home1/hgarciae/lya_emulator/dde_analysis/results/chain_logs/endeavour_lcdm_12c_minz26_maxz40_garza_boost_%j.out
#SBATCH --error=/home1/hgarciae/lya_emulator/dde_analysis/results/chain_logs/endeavour_lcdm_12c_minz26_maxz40_garza_boost_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --partition=gluscevic
#SBATCH --time=10-00:00:00

set -euo pipefail

REPO="${REPO:-/home1/hgarciae/lya_emulator}"
VENV="${VENV:-$HOME/venvs/selfinus}"

source "$VENV/bin/activate"
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

mkdir -p "$REPO/dde_analysis/results/chain_logs"
mkdir -p "$REPO/dde_analysis/results/chains_lcdm_epsilon0"
mkdir -p "$REPO/dde_analysis/results/covmats"

OLD_LCDM_PREFIX="${OLD_LCDM_PREFIX:-$REPO/dde_analysis/results/chains_lcdm_epsilon0/lcdm_epsilon0_endeavour_lcdm_12c_minz26_garza_boost}"

export LYA_BASEDIR="${LYA_BASEDIR:-$REPO/dtau-48-48}"
export LYA_TRAINDIR="${LYA_TRAINDIR:-$REPO/dtau-48-48/trained_mf}"
export COBAYA_OUTDIR_LCDM="${COBAYA_OUTDIR_LCDM:-$REPO/dde_analysis/results/chains_lcdm_epsilon0}"
export COBAYA_OUTPUT_SUFFIX="${COBAYA_OUTPUT_SUFFIX:-endeavour_lcdm_12c_minz26_maxz40_garza_boost}"
export COBAYA_RESUME="${COBAYA_RESUME:-0}"
export COBAYA_MIN_Z="${COBAYA_MIN_Z:-2.6}"
export COBAYA_MAX_Z="${COBAYA_MAX_Z:-4.0}"
export GARZA_COV_BOOST="${GARZA_COV_BOOST:-1000}"
export COBAYA_INCLUDE_EMU="${COBAYA_INCLUDE_EMU:-0}"
export COBAYA_HPRIOR="${COBAYA_HPRIOR:-1}"
export COBAYA_BHPRIOR="${COBAYA_BHPRIOR:-1}"
export COBAYA_OPRIOR="${COBAYA_OPRIOR:-0}"
export COBAYA_RMINUS1_STOP="${COBAYA_RMINUS1_STOP:-0.01}"
export COBAYA_BURN_IN="${COBAYA_BURN_IN:-2000}"
export COBAYA_MAX_SAMPLES="${COBAYA_MAX_SAMPLES:-80000}"
export USE_SIMEON_COVMAT="${USE_SIMEON_COVMAT:-1}"
export COVMAT_LCDM="${COVMAT_LCDM:-${OLD_LCDM_PREFIX}.covmat}"

CHAIN_PREFIX="${COBAYA_OUTDIR_LCDM}/lcdm_epsilon0_${COBAYA_OUTPUT_SUFFIX}"

if [ "$COBAYA_OUTPUT_SUFFIX" = "endeavour_lcdm_12c_minz26_garza_boost" ]; then
  echo "ERROR: This slurm must not write to the z<=4.6 LCDM-boost prefix."
  exit 7
fi

if [ ! -f "$LYA_BASEDIR/mf_emulator_flux_vectors.hdf5" ]; then
  echo "ERROR: Missing emulator file at $LYA_BASEDIR/mf_emulator_flux_vectors.hdf5"
  exit 3
fi

if [ "$COBAYA_RESUME" != "1" ]; then
  if [ ! -f "$COVMAT_LCDM" ]; then
    echo "ERROR: Missing proposal covmat: $COVMAT_LCDM"
    exit 5
  fi
  if [ -f "${CHAIN_PREFIX}.checkpoint" ]; then
    echo "ERROR: ${CHAIN_PREFIX}.checkpoint already exists."
    echo "This is a new max_z=4.0 LCDM chain. Resume with COBAYA_RESUME=1."
    exit 6
  fi
fi

if [ "$COBAYA_RESUME" = "1" ]; then
  echo "=== Resume preflight (LCDM max_z=4.0 Garza boost) ==="
  echo "CHAIN_PREFIX=$CHAIN_PREFIX"

  if [ ! -f "${CHAIN_PREFIX}.checkpoint" ]; then
    echo "ERROR: Missing checkpoint file: ${CHAIN_PREFIX}.checkpoint"
    exit 4
  fi

  rm -f "${CHAIN_PREFIX}.input.yaml.locked"

  if [ -f "${CHAIN_PREFIX}.covmat" ]; then
    if [ -f "${CHAIN_PREFIX}.covmat.resume_bak" ]; then
      STAMP=$(date +%Y%m%d_%H%M%S)
      mv "${CHAIN_PREFIX}.covmat" "${CHAIN_PREFIX}.covmat.stale_${STAMP}"
    else
      mv "${CHAIN_PREFIX}.covmat" "${CHAIN_PREFIX}.covmat.resume_bak"
    fi
  fi

  for yaml_file in "${CHAIN_PREFIX}.updated.yaml" "${CHAIN_PREFIX}.input.yaml"; do
    if [ -f "$yaml_file" ]; then
      grep -v '^[[:space:]]*covmat:' "$yaml_file" | grep -v '^[[:space:]]*garza_cov_boost:' > "${yaml_file}.tmp"
      mv "${yaml_file}.tmp" "$yaml_file"
    fi
  done
fi

echo "=== LCDM epsilon=0 min_z=${COBAYA_MIN_Z} max_z=${COBAYA_MAX_Z} Garza boost (12 MPI) ==="
echo "Output prefix: ${CHAIN_PREFIX}"
echo "COBAYA_RESUME=$COBAYA_RESUME GARZA_COV_BOOST=$GARZA_COV_BOOST"
echo "Proposal covmat: $COVMAT_LCDM"
echo "include_emu=$COBAYA_INCLUDE_EMU  Rminus1_stop=$COBAYA_RMINUS1_STOP"
echo "Matched to DDE z=2.6-4.0 boost. Must print N_data=280."

echo "=== Preflight import check ==="
python -c "import configobj, torch, gpytorch, cobaya, mpi4py, h5py; from fake_spectra import spectra; from lyaemu.likelihood import LikelihoodClass; print('preflight ok')"

mpirun -np 12 python dde_analysis/run_cobaya_lcdm_epsilon0_mcmc_minz26_maxz40.py
