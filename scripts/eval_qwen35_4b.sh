#!/usr/bin/env bash
# The test of Qwen3.5-4B on test_suite: one plearn eval per seed and benchmark.
# The settings: thinking cap 8,192 tokens (--max_think $MAX_THINK), test temperature 1.0 (PL_TEST_T=1.0), top-p 0.95 and top-k 20 (the
# tasks' own), presence penalty 1.5, PL_VLLM_SEED = the test seed.
# The server: context 163,840 tokens (PL_MAX_MODEL_LEN; a 150-move episode is long), up to 160 pictures a prompt (PL_MAX_IMAGES), 192 requests at once (PL_MAX_NUM_SEQS), 16,384 batched tokens
# (PL_MAX_BATCHED), GPU memory 0.85 (--mem), one GPU (TP 1).
# ADAPTER    a LoRA adapter folder, or a Hugging Face repository id of an adapter (downloaded with huggingface_hub; HF_TOKEN for a
#            private one; ADAPTER_SUBDIR: the adapter's folder in the download when it is not the top). Not set: the base model.
# MODEL_REPO a full model in place of the base model: a weights folder, or a Hugging Face repository id (for example
#            richmondsin/Qwen3.5-4B-RLVB; downloaded with huggingface_hub). Not set: the registered base model.
# BENCH      agentclinic or agentclinic_hard requires the side model and NEJM images (scripts/README.md).
#            all (the default: test_suite), roboquest (test_suite/roboquest), proworlds (test_suite/proworlds),
#            hidden_games (test_suite/hidden_games, the 7 HiddenGames on their test split; alias: games), tabletop (the three Tabletop
#            tasks of HiddenGames, for BELIEF_GATE): one benchmark of the suite
# PROWORLDS_BOARD  standard (the default) or extended: the Pro-Worlds board (the old names normal and long still work). extended: test_suite_extended (BENCH=all) or test_suite/proworlds_extended
#            (BENCH=proworlds), and the output name gets "-extended".
# TURN       two_line (the default: the RLVB turn, the belief line and the action line), one_line (the action line alone:
#            --task_args <dataset>.one_line=1 for RoboQuest, Pro-Worlds and HiddenGames; the base model's action-only test and
#            the SFT, GRPO and PPO (action-only) baselines), or vbppo (the PPO (belief + action) turn: --task_args <dataset>.vbppo=1
#            for the same datasets; VBPPO_NO_FIELDS (default all): the test prompt with no hand-written fields and no format
#            example, VBPPO_NO_FIELDS= : the training prompt; docs/training.md)
# SEEDS      the test seeds (default "0 1 2");  EVAL_GPUS the GPUs of the test server, one tensor-parallel group (default 0: one GPU)
# TAG        the output name (default: untrained_<model>, the adapter folder's name or the repository id); output
#            $PL_RUNS/eval/<TAG>[-<BENCH>][-extended][-one_line][-think<N>][-<option>]-seed<S> (BENCH all: no -<BENCH>); a new start
#            plays only the missing episodes
# QWEN35_4B_PATH  the weights folder of the base model (configs/models/qwen3.5-4b.yaml; not set: $PL_MODELS/Qwen3.5-4B)
# MAX_THINK  the thinking cap of the test in tokens (default 8192, the reported tests); another value adds -think<N> to the
#            output name (for example MAX_THINK=16384 TURN=one_line: the base model at a 16k cap)
# FINAL_SUBMIT, ONLY, ASK_ONCE, BELIEF_GATE (BELIEF_GATE_READER), REPLAY  RoboQuest and harness checks of a test (off by default; each one below, at its line)
# PL_SAVE_THOUGHTS=1  the turn records keep the thought text (plearn/api/episode.py thought_rec)
# DRY=1      print the commands, run nothing (no download)
set -euo pipefail
cd "$(dirname "$0")/.."                                      # the repository root
: "${PL_RUNS:=runs}" "${EVAL_GPUS:=0}" "${SEEDS:=0 1 2}" "${DRY:=0}" "${TURN:=two_line}" "${BENCH:=all}" "${ADAPTER:=}" "${ADAPTER_SUBDIR:=}"
: "${PROWORLDS_BOARD:=${EXPANSION:-standard}}" "${MODEL_REPO:=}" "${MAX_THINK:=8192}"
export PL_RUNS
[[ $SEEDS =~ ^[0-9]+([[:space:]]+[0-9]+)*$ ]] || { echo "SEEDS must be space-separated non-negative integers." >&2; exit 2; }
export PL_SAVE_THOUGHTS="${PL_SAVE_THOUGHTS:-1}"
[ -z "${QWEN35_4B_PATH:-}" ] || export QWEN35_4B_PATH        # configs/models/qwen3.5-4b.yaml path
MODEL=qwen3.5-4b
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
  *) echo "BENCH: all, agentclinic, agentclinic_hard, roboquest, proworlds, hidden_games or tabletop" >&2; exit 2 ;;
esac
case "$BENCH" in agentclinic|agentclinic_hard|roboquest|hidden_games|games|tabletop) ;; *) [ -n "$EXT" ] && SUF="$SUF-extended" ;; esac
TA=()
case "$TURN" in
  two_line) ;;
  one_line) TA+=(roboquest.one_line=1 proworlds.one_line=1 minesweeper.one_line=1 minigrid.one_line=1 frozenlake.one_line=1
                 sokoban.one_line=1 tabletop.one_line=1); SUF="$SUF-one_line" ;;
  vbppo) export VBPPO_NO_FIELDS="${VBPPO_NO_FIELDS-all}"   # the test of the results: no fields, no example (VBPPO_NO_FIELDS= : the training prompt)
         TA+=(roboquest.vbppo=1 proworlds.vbppo=1 minesweeper.vbppo=1 minigrid.vbppo=1 frozenlake.vbppo=1 sokoban.vbppo=1
               tabletop.vbppo=1); SUF="$SUF-vbppo${VBPPO_NO_FIELDS:+-nofields-${VBPPO_NO_FIELDS//,/_}}" ;;   # all 3 benchmarks
  *) echo "TURN: two_line, one_line or vbppo" >&2; exit 2 ;;
esac
MAX_IMAGES=160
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
DEFAULT_TAG=untrained_qwen35_4b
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
for s in $SEEDS; do
  OUT="$PL_RUNS/eval/$TAG$SUF-seed$s"
  run env PL_PRESENCE_PENALTY=1.5 PL_VLLM_SEED="$s" PL_TEST_T=1.0 PL_MAX_MODEL_LEN="$MAX_CONTEXT" PL_MAX_IMAGES="$MAX_IMAGES" PL_MAX_NUM_SEQS=192 PL_MAX_BATCHED=16384 python -m plearn eval --model "$MODEL" \
      --tasks "$TASKS" ${ARGS[@]+"${ARGS[@]}"} --max_think "$MAX_THINK" --mem "$MEM" --gpus "$EVAL_GPUS" --output_path "$OUT"
done
