#!/usr/bin/env bash
# Qwen3.8-27B RLVB. DRY=1 prints the commands without launching the trainer.
# Set RUN_EVAL=1 and RQ_GPU to evaluate the adapter on the core benchmarks after training.
set -euo pipefail
cd "$(dirname "$0")/.."
export PL_RUNS="${PL_RUNS:-runs}" PL_GPUS="${PL_GPUS:-0,1,2,3}"
export PL_ENV_SH="${PL_ENV_SH:-/dev/null}" PL_PRESENCE_PENALTY=0.0
name=rlvb_qwen38_27b
adapter="$PL_RUNS/$name/queue-$name/adapter_50"
if [[ ${DRY:-0} == 1 ]]; then
    printf '+ python -m plearn train --config %q\n' "$name"
else
    python -m plearn train --config "$name"
    [[ -f $adapter/adapter_config.json ]] || { echo "Missing adapter at $adapter" >&2; exit 3; }
fi
if [[ ${RUN_EVAL:-0} == 1 ]]; then
    METHOD=rlvb BENCH=all ADAPTER="$adapter" MODEL_REPO="" TAG="$name" bash scripts/eval_qwen38_27b.sh
fi
