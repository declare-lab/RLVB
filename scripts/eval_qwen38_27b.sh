#!/usr/bin/env bash
# Qwen3.8-27B with 8,192 thinking tokens. See docs/evaluation.md for the evaluation protocols.
# METHOD=base | belief | rlvb. BENCH=all runs HiddenGames, Pro-Worlds and RoboQuest.
# Other choices: hidden_games, proworlds, roboquest, tabletop, agentclinic, agentclinic_hard,
# codearc, androidworld and tbench. The public Terminal-Bench 2.1 launcher runs 65 tasks.
# Seeds default to 0–2, or 0–4 on AndroidWorld and Terminal-Bench. Set DRY=1 to preview.
# The RoboQuest simulator needs a rendering GPU (RQ_GPU) and its own runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
# METHOD selects the published protocol. Direct TURN/ADAPTER usage still works for ablations.
if [[ ${BENCH:-all} == androidworld ]]; then
    [[ -z ${MODEL_REPO:-} && -z ${ADAPTER:-} ]] || {
        echo "AndroidWorld needs full weights in QWEN38_27B_PATH and RLVB_27B_PATH." >&2; exit 2; }
    if [[ -z ${AW_UNIT:-} ]]; then
        if [[ -z ${METHOD:-} ]]; then
            case "${TURN:-two_line}" in
                one_line) METHOD=base ;;
                two_line) METHOD=belief ;;
                *) echo "AndroidWorld expects METHOD=base, belief or rlvb." >&2; exit 2 ;;
            esac
        fi
        case "$METHOD:${TURN:-}" in
            base:|base:one_line|belief:|belief:two_line|rlvb:|rlvb:two_line) ;;
            *) echo "Inconsistent AndroidWorld method and turn format." >&2; exit 2 ;;
        esac
        export METHOD
    fi
    exec bash scripts/eval_androidworld_exploration.sh
fi
case "${METHOD:-}" in
  base|belief)
    [[ -z ${ADAPTER:-} ]] || { echo "An adapter changes the baseline weights." >&2; exit 2; }
    if [[ $METHOD == base ]]; then EXPECT=one_line; else EXPECT=two_line; fi ;;
  rlvb)
    EXPECT=two_line
    if [[ -z ${ADAPTER:-} ]]; then
      MODEL_REPO=${MODEL_REPO:-${RLVB_27B_PATH:-richmondsin/Qwen3.8-27B-RLVB}}
    elif [[ -n ${MODEL_REPO:-} ]]; then
      echo "Choose either full RLVB weights or an adapter with QWEN38_27B_PATH." >&2; exit 2
    fi ;;
  "") EXPECT=${TURN:-two_line} ;;
  *) echo "METHOD must be base, belief or rlvb." >&2; exit 2 ;;
esac
[[ ${TURN:-$EXPECT} == "$EXPECT" ]] || { echo "METHOD=$METHOD requires TURN=$EXPECT." >&2; exit 2; }
TURN=$EXPECT
case "${BENCH:-all}" in
  codearc) BENCH=codearc_write_anon ;;
  tbench|terminal_bench) BENCH=tbench; : "${SEEDS:=0 1 2 3 4}" ;;
esac
: "${PL_RUNS:=runs}" "${EVAL_GPUS:=0}" "${SEEDS:=0 1 2}" "${DRY:=0}" "${TURN:=two_line}" "${BENCH:=all}" "${ADAPTER:=}" "${ADAPTER_SUBDIR:=}"
: "${PROWORLDS_BOARD:=${EXPANSION:-standard}}" "${MODEL_REPO:=}" "${MAX_THINK:=8192}" "${RQ_VERSION:=sim}"
export PL_RUNS
[[ $SEEDS =~ ^[0-9]+([[:space:]]+[0-9]+)*$ ]] || { echo "SEEDS must be space-separated non-negative integers." >&2; exit 2; }
export PL_SAVE_THOUGHTS="${PL_SAVE_THOUGHTS:-1}"
[ -z "${QWEN38_27B_PATH:-}" ] || export QWEN38_27B_PATH      # configs/models/qwen3.8-27b.yaml path
MODEL=qwen3.8-27b
run() { echo "+ $(printf '%q ' "$@")"; [ "$DRY" = 1 ] || "$@"; }   # the command, quoted as the shell reads it
case "$PROWORLDS_BOARD" in
  standard|normal) EXT="" ;;                                # normal: the old name of the standard board
  extended|long) EXT="_extended" ;;                         # long: the old name of the extended board
  *) echo "PROWORLDS_BOARD: standard or extended" >&2; exit 2 ;;
esac
case "$BENCH" in
  all) TASKS=test_suite$EXT; SUF="" ;;
  roboquest) TASKS=test_suite/roboquest; SUF="-roboquest" ;;
  proworlds) TASKS=test_suite/proworlds$EXT; SUF="-$BENCH" ;;
  hidden_games|games) TASKS=test_suite/hidden_games; SUF="-$BENCH" ;;
  agentclinic) TASKS=agentclinic; SUF="-agentclinic" ;;
  agentclinic_hard) TASKS=agentclinic_medqa_hard2,agentclinic_nejm_hard; SUF="-agentclinic_hard" ;;
  tabletop) TASKS=tabletop; SUF="-tabletop" ;;
  codearc_write_anon) TASKS=codearc_write_anon_p1,codearc_write_anon_p2; SUF="-codearc" ;;
  tbench) TASKS=tbench; SUF="-tbench21-subset65" ;;
  *) echo "BENCH: all, agentclinic, agentclinic_hard, roboquest, proworlds, hidden_games, tabletop, codearc, androidworld or tbench" >&2; exit 2 ;;
esac
case "$BENCH" in agentclinic|agentclinic_hard|roboquest|hidden_games|games|tabletop|codearc_write_anon|tbench) ;; *) [ -n "$EXT" ] && SUF="$SUF-extended" ;; esac
TA=()
EV=()
MAX_IMAGES=160
case "$BENCH" in codearc_write_anon) MAX_IMAGES=128 ;; esac
case "$RQ_VERSION" in                                        # the RoboQuest version (only when the test has RoboQuest)
  sim) case "$BENCH" in
         all|roboquest)
           TA+=(roboquest.version=sim roboquest.bridges=2 roboquest.dial_zoom=true)
           EV+=(RQ_SIM_FULL=1)
           MAX_IMAGES=604                                    # start view + 150 moves, up to four images per observation
           SUF="$SUF-sim" ;;
       esac ;;
  text) ;;
  *) echo "RQ_VERSION: sim or text" >&2; exit 2 ;;
esac
[ -z "${RQ_GPU:-}" ] || EV+=(RQ_GPU="$RQ_GPU")        # the GPU of the simulator bridges (not set: the server's first GPU)
case "$TURN" in
  two_line) ;;
  one_line) TA+=(roboquest.one_line=1 proworlds.one_line=1 minesweeper.one_line=1 minigrid.one_line=1 frozenlake.one_line=1
                 sokoban.one_line=1 tabletop.one_line=1 codearc.one_line=1); SUF="$SUF-one_line" ;;
  vbppo) case "$BENCH" in codearc_write_anon) echo "TURN=vbppo: the PPO (belief + action) turn has no CodeARC prompt" >&2; exit 2 ;;
             tbench) echo "TURN=vbppo: the PPO (belief + action) turn has no Terminal-Bench prompt" >&2; exit 2 ;;
           esac
         export VBPPO_NO_FIELDS="${VBPPO_NO_FIELDS-all}"   # the test of the results: no fields, no example (VBPPO_NO_FIELDS= : the training prompt)
         TA+=(roboquest.vbppo=1 proworlds.vbppo=1 minesweeper.vbppo=1 minigrid.vbppo=1 frozenlake.vbppo=1 sokoban.vbppo=1
               tabletop.vbppo=1); SUF="$SUF-vbppo${VBPPO_NO_FIELDS:+-nofields-${VBPPO_NO_FIELDS//,/_}}" ;;   # all 3 benchmarks
  *) echo "TURN: two_line, one_line or vbppo" >&2; exit 2 ;;
esac
MAX_CONTEXT=163840
case "$BENCH" in
  agentclinic|agentclinic_hard)
    MAX_CONTEXT=81920
    MAX_IMAGES=128
    # The clinic has its own prompt, independent of the game task arguments.
    case "$TURN" in
      one_line) TA=(agentclinic.one_line=1) ;;
      vbppo) TA=(agentclinic.vbppo=1) ;;
    esac ;;
esac
if [ "$BENCH" = codearc_write_anon ]; then
  TA=(); [ "$TURN" != one_line ] || TA=(codearc.one_line=1)
fi
if [ "$BENCH" = tbench ]; then                                # its own prompt, and the docker command with the repairs of the test set-up
  TA=(); [ "$TURN" != one_line ] || TA=(tbench.one_line=1)
  EV+=(PL_DOCKER="${PL_DOCKER:-$PWD/plearn/tasks/tbench/docker/docker.sh}" PL_TBENCH_CONTAINERS="${PL_TBENCH_CONTAINERS:-16}")
fi
[[ "$MAX_THINK" =~ ^[1-9][0-9]*$ ]] || { echo "MAX_THINK: a number of tokens" >&2; exit 2; }
[ "$MAX_THINK" = 8192 ] || SUF="$SUF-think$MAX_THINK"         # another thinking cap than the reported tests' 8,192
# FINAL_SUBMIT=1 (default: off, the reported tests): a RoboQuest episode that has used all its decisions without a SUBMIT gets
# one more turn that asks for the SUBMIT alone (--task_args roboquest.final_submit=1); the output folder gets -final_submit
[ "${FINAL_SUBMIT:-0}" = 1 ] && { TA+=(roboquest.final_submit=1); SUF="$SUF-final_submit"; }
# FINAL_SUBMIT=prefill: in that turn the model does not think again; its reply is started as 'ACTION: SUBMIT' and it writes only the
# answer, after its own last belief line (--task_args roboquest.final_submit=prefill); the output folder gets -final_submit_prefill
[ "${FINAL_SUBMIT:-0}" = prefill ] && { TA+=(roboquest.final_submit=prefill); SUF="$SUF-final_submit_prefill"; }
# ONLY=<file> (with BENCH=roboquest): lines '<task> <instance id>'; the test plays these RoboQuest instances alone, and only the
# tasks that the file names (--task_args roboquest.only=<file>); the output folder gets -only
if [ -n "${ONLY:-}" ]; then
  [ "$BENCH" = roboquest ] || { echo "ONLY: with BENCH=roboquest" >&2; exit 2; }
  [ -f "$ONLY" ] || { echo "ONLY: no file $ONLY" >&2; exit 2; }
  ONLY=$(cd "$(dirname "$ONLY")" && pwd)/$(basename "$ONLY")
  TASKS=$(grep -v '^#' "$ONLY" | awk 'NF {print "roboquest_text_" $1}' | sort -u | paste -sd, -)
  TA+=(roboquest.only="$ONLY"); SUF="$SUF-only"
fi
# ASK_ONCE=1 (default: off): the ask-once baseline, a harness check on all three benchmarks. The first SUBMIT of an episode is not
# carried out; the agent is asked once to check whether the evidence identifies the answer and plays that turn again
# (PL_ASK_ONCE=1, plearn/evaluator.py ask_once); the output folder gets -ask_once
[ "${ASK_ONCE:-0}" = 1 ] && { export PL_ASK_ONCE=1; SUF="$SUF-ask_once"; }
# ASK_ONCE=think: the same, and the agent also sees the reasoning of its first reply (PL_ASK_ONCE=think); folder suffix -ask_once_think
[ "${ASK_ONCE:-0}" = think ] && { export PL_ASK_ONCE=think; SUF="$SUF-ask_once_think"; }
# BELIEF_GATE=1 (default: off): the belief gate, a harness check on the tasks whose belief line the harness can read (the Tabletop
# tasks and Pro-Worlds; on the other tasks it does nothing, so use BENCH=tabletop and BENCH=proworlds; with BELIEF_GATE_READER
# auto or self, below, also RoboQuest, MiniGrid and MineSweeper). A SUBMIT whose own belief
# line names several answers is not carried out: the agent sees its reply and that the answer is not accepted, and plays the turn
# again (PL_BELIEF_GATE_TRIES times, default 1); if it still submits with several answers, the turn is used without an action.
# The last turn, and a turn with no evidence action left, accept any answer (PL_BELIEF_GATE=1, plearn/evaluator.py belief_gate).
# Not with ASK_ONCE. The output folder gets -belief_gate
[ "${BELIEF_GATE:-0}" = 1 ] && { [ "${ASK_ONCE:-0}" = 0 ] || { echo "BELIEF_GATE: not with ASK_ONCE" >&2; exit 2; }; export PL_BELIEF_GATE=1; SUF="$SUF-belief_gate"; }
# BELIEF_GATE_READER (with BELIEF_GATE=1): who reads the belief line for the gate (PL_BELIEF_GATE_READER). parser (the default):
# the task's own reading, on the Tabletop tasks and Pro-Worlds only. auto: the task's own reading where it has one, else the
# self-check: the tested model reads its own line with the task's text and answers ONE (one complete answer) or SEVERAL (a part
# left open); this gates RoboQuest, MiniGrid and MineSweeper too (FrozenLake and Sokoban have no SUBMIT). self: the self-check on
# every task. The self-check thinks at most PL_BELIEF_GATE_READ_THINK tokens (default 2048). auto and self add -auto or -self to
# the output folder (after -belief_gate), so their episodes never mix with the parser gate's.
if [ "${BELIEF_GATE:-0}" = 1 ]; then
  case "${BELIEF_GATE_READER:=parser}" in
    parser) export PL_BELIEF_GATE_READER=parser ;;
    auto|self) export PL_BELIEF_GATE_READER="$BELIEF_GATE_READER"; SUF="$SUF-$BELIEF_GATE_READER" ;;
    *) echo "BELIEF_GATE_READER: parser, auto or self (not $BELIEF_GATE_READER)" >&2; exit 2 ;;
  esac
fi
# REPLAY=<turns file> (with BENCH=roboquest): the turns of an earlier test (a gzip CSV, one row per turn: benchmark, task, spec,
# turn, kind, belief, action, feedback; plearn/tasks/roboquest/bench_env.py _logged); every episode first carries out its logged turns in the simulator, without the model, and the model plays only what is left
# (--task_args roboquest.replay=<file>); the output folder gets -replay. With ONLY and FINAL_SUBMIT=1: the SUBMIT turn alone.
if [ -n "${REPLAY:-}" ]; then
  [ "$BENCH" = roboquest ] || { echo "REPLAY: with BENCH=roboquest" >&2; exit 2; }
  [ -f "$REPLAY" ] || { echo "REPLAY: no file $REPLAY" >&2; exit 2; }
  REPLAY=$(cd "$(dirname "$REPLAY")" && pwd)/$(basename "$REPLAY")
  TA+=(roboquest.replay="$REPLAY"); SUF="$SUF-replay"
fi
download() {                                                 # a Hugging Face repository id -> its local folder in DL (DRY: a placeholder)
  if [ "$DRY" = 1 ]; then echo "# download $1 (huggingface_hub snapshot_download)"; DL="<the download of $1>"
  else DL=$(python -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' "$1"); fi
}
is_repo() { [ ! -e "$1" ] && [[ "$1" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]]; }
DEFAULT_TAG=untrained_qwen38_27b
if [ -n "$MODEL_REPO" ]; then                                # a full model: its folder is the --model
  if is_repo "$MODEL_REPO"; then DEFAULT_TAG=${MODEL_REPO//\//_}; download "$MODEL_REPO"; MODEL=$DL
  else DEFAULT_TAG=$(basename "$MODEL_REPO"); MODEL=$MODEL_REPO; fi
fi
ARGS=()
if [ -z "$ADAPTER" ]; then TAG=${TAG:-$DEFAULT_TAG}
elif ! is_repo "$ADAPTER"; then TAG=${TAG:-$(basename "$ADAPTER")}; ARGS=(--adapter "$ADAPTER")
else                                                         # a Hugging Face repository id
  TAG=${TAG:-${ADAPTER//\//_}}
  download "$ADAPTER"; AD=$DL
  if [ "$DRY" != 1 ]; then
    [ -n "$ADAPTER_SUBDIR" ] && AD="$AD/$ADAPTER_SUBDIR"
    if [ ! -f "$AD/adapter_config.json" ]; then                # one adapter folder inside the download
      found=()
      while IFS= read -r file; do found+=("${file%/*}"); done < <(find "$AD" -name adapter_config.json | sort)
      [ "${#found[@]}" = 1 ] || { echo "$ADAPTER: ${#found[@]} adapter folders (${found[*]:-none}); set ADAPTER_SUBDIR (a full model: MODEL_REPO)" >&2; exit 3; }
      AD=${found[0]}
    fi
  fi
  ARGS=(--adapter "$AD")
fi
[ ${#TA[@]} -gt 0 ] && ARGS+=(--task_args "${TA[@]}")
MEM=${MEM:-0.85}
TB_SPEC='{"method":"mtp","num_speculative_tokens":3}'              # tbench: the model's own draft head (speed only)
fast() {                                                     # fast SEED OUT: FAST = the extra env of one seed
  FAST=()
  case "$BENCH" in
    codearc_write_anon) MEM=${MEM_CW:-0.85}
      FAST=(PL_EVAL_THREADS="${PL_EVAL_THREADS:-96}" PL_KV_OFFLOAD_GIB="${PL_KV_OFFLOAD_GIB:-80}" CW_JOURNAL="${CW_JOURNAL:-$2-turns}" CW_ID="${CW_ID:-codearc-$(basename "$2")}") ;;
    tbench) FAST=(PL_KV_OFFLOAD_GIB="${PL_KV_OFFLOAD_GIB:-80}" PL_VLLM_SPEC="${PL_VLLM_SPEC-$TB_SPEC}") ;;
  esac
}
for s in $SEEDS; do
  OUT="$PL_RUNS/eval/$TAG$SUF-seed$s"; fast "$s" "$OUT"
  run env ${EV[@]+"${EV[@]}"} PL_PRESENCE_PENALTY=0.0 PL_VLLM_SEED="$s" PL_TEST_T=1.0 PL_MAX_MODEL_LEN="$MAX_CONTEXT" PL_MAX_IMAGES="$MAX_IMAGES" PL_MAX_NUM_SEQS=192 PL_MAX_BATCHED=16384 ${FAST[@]+"${FAST[@]}"} python -m plearn eval --model "$MODEL" \
      --tasks "$TASKS" ${ARGS[@]+"${ARGS[@]}"} --max_think "$MAX_THINK" --mem "$MEM" --gpus "$EVAL_GPUS" --output_path "$OUT"
done
