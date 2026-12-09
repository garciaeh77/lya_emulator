#!/bin/bash
# Unboosted DDE chain, min_z=2.6, max_z=4.0
# Prefix: dde_epsilon_endeavour_ddeeps_12c_minz26_maxz40_noboost
#
# Same as job 7361364 (max_z=4.0 Garza boost) except:
#   GARZA_COV_BOOST unset
#   COBAYA_OUTPUT_SUFFIX=endeavour_ddeeps_12c_minz26_maxz40_noboost
# Proposal covmat: that boosted chain's .covmat.
#
# Submit when a gluscevic node is free (after 7361364 or 7307341 ends):
#   sbatch dde_analysis/cluster_runs/run_endeavour_ddeeps_12c_minz26_maxz40_noboost.slurm
#
# Resume:
#   sbatch --export=COBAYA_RESUME=1 \
#     dde_analysis/cluster_runs/run_endeavour_ddeeps_12c_minz26_maxz40_noboost.slurm
#
#SBATCH --job-name=dde_nb_z40
#SBATCH --output=/home1/hgarciae/lya_emulator/dde_analysis/results/chain_logs/endeavour_ddeeps_12c_minz26_maxz40_noboost_%j.out
#SBATCH --error=/home1/hgarciae/lya_emulator/dde_analysis/results/chain_logs/endeavour_ddeeps_12c_minz26_maxz40_noboost_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --partition=gluscevic
#SBATCH --time=14-00:00:00

set -euo pipefail

REPO="${REPO:-/home1/hgarciae/lya_emulator}"
VENV="${VENV:-$HOME/venvs/selfinus}"

source "$VENV/bin/activate"
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

mkdir -p "$REPO/dde_analysis/results/chain_logs"
mkdir -p "$REPO/dde_analysis/results/chains_dde_epsilon_12"
mkdir -p "$REPO/dde_analysis/results/covmats"
mkdir -p "$REPO/dde_analysis/covariance"

BOOST_PREFIX="${BOOST_PREFIX:-$REPO/dde_analysis/results/chains_dde_epsilon_12/dde_epsilon_endeavour_ddeeps_12c_minz26_maxz40_garza_boost}"

export LYA_BASEDIR="${LYA_BASEDIR:-$REPO/dtau-48-48}"
export LYA_TRAINDIR="${LYA_TRAINDIR:-$REPO/dtau-48-48/trained_mf}"
export COBAYA_OUTDIR_DDE="${COBAYA_OUTDIR_DDE:-$REPO/dde_analysis/results/chains_dde_epsilon_12}"
export COBAYA_OUTPUT_SUFFIX="${COBAYA_OUTPUT_SUFFIX:-endeavour_ddeeps_12c_minz26_maxz40_noboost}"
export COBAYA_RESUME="${COBAYA_RESUME:-0}"
export COBAYA_MIN_Z="${COBAYA_MIN_Z:-2.6}"
export COBAYA_MAX_Z="${COBAYA_MAX_Z:-4.0}"
unset GARZA_COV_BOOST
export COBAYA_INCLUDE_EMU="${COBAYA_INCLUDE_EMU:-0}"
export COBAYA_HPRIOR="${COBAYA_HPRIOR:-1}"
export COBAYA_BHPRIOR="${COBAYA_BHPRIOR:-1}"
export COBAYA_OPRIOR="${COBAYA_OPRIOR:-0}"
export COBAYA_RMINUS1_STOP="${COBAYA_RMINUS1_STOP:-0.01}"
export COBAYA_BURN_IN="${COBAYA_BURN_IN:-2000}"
export COBAYA_MAX_SAMPLES="${COBAYA_MAX_SAMPLES:-80000}"
export USE_DDE_COVMAT="${USE_DDE_COVMAT:-1}"
export COVMAT_DDE="${COVMAT_DDE:-${BOOST_PREFIX}.covmat}"

CHAIN_PREFIX="${COBAYA_OUTDIR_DDE}/dde_epsilon_${COBAYA_OUTPUT_SUFFIX}"

if [ "$COBAYA_OUTPUT_SUFFIX" = "endeavour_ddeeps_12c_minz26_maxz40_garza_boost" ]; then
  echo "ERROR: This slurm must not write to the boosted prefix."
  exit 7
fi

if [ ! -f "$LYA_BASEDIR/mf_emulator_flux_vectors.hdf5" ]; then
  echo "ERROR: Missing emulator file at $LYA_BASEDIR/mf_emulator_flux_vectors.hdf5"
  exit 3
fi

if [ "$COBAYA_RESUME" != "1" ]; then
  if [ ! -f "$COVMAT_DDE" ]; then
    echo "ERROR: Missing proposal covmat: $COVMAT_DDE"
    echo "Wait until the boosted max_z=4.0 chain has written a .covmat."
    exit 5
  fi
  if [ -f "${CHAIN_PREFIX}.checkpoint" ]; then
    echo "ERROR: ${CHAIN_PREFIX}.checkpoint already exists."
    echo "This is a new unboosted max_z=4.0 chain. Do not overwrite. Resume with COBAYA_RESUME=1."
    exit 6
  fi
  if [ -f "${BOOST_PREFIX}.checkpoint" ]; then
    echo "Boosted chain prefix left untouched: $BOOST_PREFIX"
  fi
fi

if [ "$COBAYA_RESUME" = "1" ]; then
  echo "=== Resume preflight (max_z=4.0 unboosted chain) ==="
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
      grep -v '^[[:space:]]*covmat:' "$yaml_file" > "${yaml_file}.tmp"
      mv "${yaml_file}.tmp" "$yaml_file"
    fi
  done
fi

echo "=== Unboosted DDE min_z=${COBAYA_MIN_Z} max_z=${COBAYA_MAX_Z} (12 MPI) ==="
echo "Output prefix: ${CHAIN_PREFIX}"
echo "COBAYA_RESUME=$COBAYA_RESUME"
echo "GARZA_COV_BOOST=${GARZA_COV_BOOST-UNSET}"
echo "USE_DDE_COVMAT=$USE_DDE_COVMAT"
echo "Proposal covmat: $COVMAT_DDE"
echo "include_emu=$COBAYA_INCLUDE_EMU  Rminus1_stop=$COBAYA_RMINUS1_STOP"
echo "hprior=$COBAYA_HPRIOR bhprior=$COBAYA_BHPRIOR oprior=$COBAYA_OPRIOR"
echo "burn_in=$COBAYA_BURN_IN max_samples=$COBAYA_MAX_SAMPLES"

mpirun -np 12 python dde_analysis/run_cobaya_epsilon_mcmc_minz26.py
