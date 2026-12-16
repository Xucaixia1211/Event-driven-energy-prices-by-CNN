#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4

case "${1:-}" in
  empirical)        python3 -B -m application.paper_analysis ;;
  empirical-smoke)  python3 -B -m application.paper_analysis --smoke ;;
  simulation)       python3 -B -m simulation.paper_rules --repeats 500 ;;
  simulation-smoke) python3 -B -m simulation.paper_rules --repeats 1 --scenario mixed --n 200 ;;
  all)
    python3 -B -m application.paper_analysis
    python3 -B -m simulation.paper_rules --repeats 500
    ;;
  *)
    echo "Usage: $0 {empirical|empirical-smoke|simulation|simulation-smoke|all}" >&2
    exit 2
    ;;
esac
