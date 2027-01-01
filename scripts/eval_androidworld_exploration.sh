#!/usr/bin/env bash
# Qwen3.8-27B on AndroidWorld (exploration). Start the phones with scripts/androidworld_phone.sh.
# Base               METHOD=base   scripts/eval_androidworld_exploration.sh
# Base (w/ belief)   METHOD=belief scripts/eval_androidworld_exploration.sh
# RLVB        METHOD=rlvb   scripts/eval_androidworld_exploration.sh
# QWEN38_27B_PATH and RLVB_27B_PATH point to the full local models.
# AW_SLOT selects a phone. AW_UNIT instead selects a distributed assignment (0 to 9).
# EVAL_GPUS selects the GPU. SEEDS selects the task seeds. DRY=1 prints the assignment.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
export PL_VLLM_SEED=1 PL_EVAL_THREADS=4 PL_MAX_NUM_SEQS=4 PL_MAX_BATCHED=16384 PL_MAX_MODEL_LEN=65536
export PL_TEST_T=0 PL_MAX_IMAGES=2 PL_PRESENCE_PENALTY=0
export PL_MM_SIZE='{"shortest_edge":65536,"longest_edge":16777216}'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
unset PL_VLLM_SPEC PL_KV_OFFLOAD_GIB PL_VLLM_ARGS PL_VLLM_REMOTE PL_ASK_ONCE PL_BELIEF_GATE PL_EVAL_ORDER PL_SAVE_THOUGHTS PL_EVAL_SERVER_URL PL_SRV307_NEW PL_REMOTE_SERVE
read -ra seeds <<< "${SEEDS:-0 1 2 3 4}"
args=(--gpu "${EVAL_GPUS:-0}" --seeds "${seeds[@]}" --out "${AW_OUT:-${PL_RUNS:-runs}/androidworld_exploration}")
if [[ -n ${AW_UNIT:-} ]]; then
    [[ -z ${METHOD:-} && -z ${AW_SLOT:-} ]] || { echo "AW_UNIT sets method and slots" >&2; exit 2; }
    args+=(--unit "$AW_UNIT")
else
    args+=(--method "${METHOD:-base}" --slot "${AW_SLOT:-0}")
fi
if [[ ${DRY:-0} == 1 ]]; then args+=(--dry); fi
exec "${PYTHON:-python3}" -Bu benchmarks/androidworld_exploration/evaluate.py "${args[@]}"
