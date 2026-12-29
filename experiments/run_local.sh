#!/usr/bin/env bash
# Every local (CPU) experiment in order. Works in Git Bash on Windows.
# Usage: bash experiments/run_local.sh [phase ...]   e.g.  bash experiments/run_local.sh grpo noise
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/Scripts/python}"
[ -x "$PY" ] || PY=python
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
phases=("${@:-check baseline grpo patches noise detection plots}")
for phase in ${phases[@]}; do
  case "$phase" in
    check)     "$PY" experiments/phase1_check.py --config configs/phase1.yaml ;;
    baseline)  "$PY" experiments/phase2_baseline.py --config configs/phase2_baseline.yaml ;;
    grpo)      for n in 1 5 20; do "$PY" -m zti.train.grpo --config configs/grpo_n$n.yaml; done ;;
    patches)   "$PY" experiments/phase4_patches.py --config configs/phase4_patches.yaml ;;
    noise)     "$PY" experiments/phase5_noise.py --config configs/phase5_noise.yaml ;;
    detection) "$PY" experiments/phase6_detection.py --config configs/phase6_detection.yaml ;;
    plots)     "$PY" experiments/make_plots.py ;;
    *) echo "unknown phase: $phase"; exit 1 ;;
  esac
done
