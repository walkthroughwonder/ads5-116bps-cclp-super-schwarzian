#!/usr/bin/env bash
set -euo pipefail

MODE="${1:---verify-fast}"
PY="${PYTHON:-python3}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "================================================================================"
echo " PAPER IV: 5D 1/16-BPS CCLP SUPER-SCHWARZIAN & ASYMPTOTIC PT-EP SUITE ($MODE)"
echo "================================================================================"

if [[ "$MODE" == "--full" ]]; then
  echo "[1/2] Running full recomputation of Gates 5D-00..5D-07, datasets & figure..."
  "$PY" -u src/verify_all_paper4.py --full
  echo "[2/2] Note: --full regenerated data/*.json and figures/fig_p4_5d_116bps_discovery.png; all numerical gates passed."
else
  echo "[1/2] Running 8-gate fast verification + live factored-Delta_r / PT-EP / D_RS checks..."
  "$PY" -u src/verify_all_paper4.py --verify-fast
  echo "[2/2] Verifying SHA-256 cryptographic manifest..."
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c MANIFEST_SHA256.txt
  else
    sha256sum -c MANIFEST_SHA256.txt
  fi
fi

echo "ALL PAPER IV CHECKS PASSED CLEANLY!"
