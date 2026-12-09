#!/usr/bin/env python3
"""Morning chain check for the paper DDE rerun (z=2.6-4.0).

On Endeavour:

  source $HOME/venvs/selfinus/bin/activate
  cd /home1/hgarciae/lya_emulator
  python dde_analysis/cluster_runs/check_chain_status.py
  python dde_analysis/cluster_runs/check_chain_status.py --limits
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TARGET = 0.01

DDE = os.path.join(
    REPO,
    "dde_analysis",
    "results",
    "chains_dde_epsilon_12",
    "dde_epsilon_endeavour_ddeeps_12c_minz26_maxz40_garza_boost",
)
LCDM = os.path.join(
    REPO,
    "dde_analysis",
    "results",
    "chains_lcdm_epsilon0",
    "lcdm_epsilon0_endeavour_lcdm_12c_minz26_garza_boost",
)

# Sunday 6 Dec evening snapshot, for --limits comparison only.
PAPER_UL68, PAPER_UL95 = 0.175, 0.437
SUN_UL68, SUN_UL95 = 0.222, 0.579
SUN_MED = 0.140


def run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    except Exception as exc:
        return f"(could not run {' '.join(cmd)}: {exc})\n"


def parse_progress(path: str) -> list[tuple[float, dt.datetime, float, float]]:
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            bits = line.split()
            if len(bits) < 4:
                continue
            try:
                n = float(bits[0])
                stamp = dt.datetime.fromisoformat(bits[1])
                acc = float(bits[2])
                r = float(bits[3])
            except ValueError:
                continue
            rows.append((n, stamp, acc, r))
    return rows


def eta_hours(rows: list[tuple[float, dt.datetime, float, float]]) -> str:
    if len(rows) < 2:
        return "not enough .progress lines"
    r_now = rows[-1][3]
    if r_now <= TARGET:
        return "already at target"
    # Use last ~3 intervals; ignore upward wiggles.
    drops = []
    for (n0, t0, _, r0), (n1, t1, _, r1) in zip(rows[-4:-1], rows[-3:]):
        dt_h = (t1 - t0).total_seconds() / 3600.0
        if dt_h <= 0 or r1 >= r0 or r1 <= 0:
            continue
        tau = dt_h / __import__("math").log(r0 / r1)
        drops.append(tau * __import__("math").log(r_now / TARGET))
    if not drops:
        return "R-1 is not dropping in the last few updates (normal wobble)"
    hrs = sorted(drops)[len(drops) // 2]
    when = rows[-1][1] + dt.timedelta(hours=hrs)
    return f"~{hrs:.0f} h from last .progress  ->  {when:%Y-%m-%d %H:%M}  (noisy; Gelman-Rubin wiggles)"


def print_chain(title: str, prefix: str, note: str = "") -> float | None:
    print("=" * 64)
    print(title)
    if note:
        print(note)
    prog = prefix + ".progress"
    rows = parse_progress(prog)
    if not rows:
        print(f"  missing {prog}")
        return None
    n, stamp, acc, r = rows[-1]
    print(f"  last update : {stamp}")
    print(f"  N           : {n:.0f}")
    print(f"  acceptance  : {acc:.4f}")
    print(f"  R-1         : {r:.6f}   (target {TARGET})")
    print(f"  status      : {'CONVERGED' if r <= TARGET else 'still running'}")
    print(f"  ETA         : {eta_hours(rows)}")
    print("  last lines  :")
    for n, stamp, acc, r in rows[-5:]:
        print(f"    {n:10.0f}  {stamp.isoformat()}  acc={acc:.4f}  R-1={r:.6f}")
    return rows[-1][3]


def epsilon_limits(prefix: str) -> dict:
    from getdist.mcsamples import loadMCSamples

    samples = loadMCSamples(prefix, settings={"ignore_rows": 0.3})
    i = samples.index["epsilon"]
    med = samples.confidence(i, 0.5)
    lo = samples.confidence(i, 0.16)
    hi = samples.confidence(i, 0.84)
    return dict(
        N=samples.numrows,
        med=med,
        lo=lo,
        hi=hi,
        ul68=samples.confidence(i, 0.32, upper=True),
        ul95=samples.confidence(i, 0.05, upper=True),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limits",
        action="store_true",
        help="GetDist 30% burn-in epsilon limits for the z<=4.0 DDE chain",
    )
    args = parser.parse_args()

    print(f"repo: {REPO}")
    print()
    print("squeue -u $USER")
    print(run(["squeue", "-u", os.environ.get("USER", "hgarciae")]))

    r_dde = print_chain(
        "DDE  z=2.6-4.0  (paper chain)",
        DDE,
    )
    print()
    print_chain(
        "LCDM boost  (NOT used for this paper version)",
        LCDM,
        note="Paper LCDM is the unboosted minz26 chain, already done.",
    )

    if args.limits:
        print()
        print("=" * 64)
        print("GetDist epsilon, 30% burn-in, NEW z<=4.0 chain")
        new = epsilon_limits(DDE)
        print(f"  N after burn     {new['N']}")
        print(
            f"  median 68%       {new['med']:.3f} "
            f"+{new['hi']-new['med']:.3f} -{new['med']-new['lo']:.3f}"
        )
        print(f"  one-sided 68% UL {new['ul68']:.3f}    (paper {PAPER_UL68:.3f}; Sun night {SUN_UL68:.3f})")
        print(f"  one-sided 95% UL {new['ul95']:.3f}    (paper {PAPER_UL95:.3f}; Sun night {SUN_UL95:.3f})")
        print("  Pantheon+ 0.36 | DES Y5 0.71 | Union3 1.0")
        if r_dde is not None and r_dde > TARGET:
            print("  PRELIMINARY until R-1 <= 0.01. Do not put these digits in the paper.")
        else:
            print("  R-1 <= 0.01: these are the numbers to put in the paper.")

    print()
    print("Paste this whole printout.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
