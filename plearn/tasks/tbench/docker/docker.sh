#!/usr/bin/env bash
# The docker command of the Terminal-Bench 2.1 tests (PL_DOCKER; scripts/eval_qwen38_27b.sh sets it). It passes every call on to docker and
# repairs faults of the test set-up, the same for every method. Test files, time limits and memory limits stay as they are.
#   run    a 60 GB limit per file; one torch thread in the 5 one-CPU tasks where torch starts a thread for every core of the machine.
#   tests  - uv 0.9.5 (the version that test.sh installs) is put into the container, so the tests also run when the agent broke apt
#            (PL_TB_UV: its folder, written by `python -m plearn.tasks.tbench.prepare --fetch`; without it test.sh installs uv itself);
#          - name servers come back when the container cannot look up github.com;
#          - torch-pipeline-parallelism: one torch thread;
#          - mailman: a mail connection without any answer for 600 s ends with an error (pltest_socklimit.py);
#          - qemu-startup, qemu-alpine-ssh: apt takes the curl of the main archive (the security archive lists one that it no longer has).
#   other  steps of the harness in a container: guard.sh acts only when a step hangs because the container is stuck at its memory limit.
H=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); DK=${PL_DOCKER_BIN:-$(command -v docker)}; UV=${PL_TB_UV:-$HOME/.cache/plearn/uv-0.9.5}
quiet() { "$@" > /dev/null 2>&1 < /dev/null; }
if [ "${1:-}" = run ]; then shift; X=()
  for a in "$@"; do case "$a" in
    alexgshaw/pytorch-model-recovery:*|alexgshaw/hf-model-inference:*|alexgshaw/mteb-retrieve:*|alexgshaw/sam-cell-seg:*|alexgshaw/torch-pipeline-parallelism:*)
      X=(-e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1) ;; esac; done
  exec "$DK" run ${PL_UNIT_TAG:+--label "plearn.unit=$PL_UNIT_TAG"} --ulimit fsize=60000000000:60000000000 "${X[@]}" "$@"
fi
if [ "${1:-}" = exec ] && [[ "${!#}" == *'"$P/tests/test.sh" > "$P/logs/verifier/test-stdout.txt"'* ]]; then
  for a in "$@"; do [[ "$a" == plearn-tb-* ]] || continue
    if [ -x "$UV/uvx" ] && ! quiet "$DK" exec -u root "$a" sh -c '[ -e /root/.local/bin/uvx ]'; then
      quiet "$DK" exec -u root "$a" mkdir -p /root/.local/bin; quiet "$DK" cp -q "$UV/." "$a":/root/.local/bin; fi
    quiet "$DK" exec -u root "$a" sh -c 'getent hosts github.com || { sleep 5; getent hosts github.com; }; r=$?; [ $r = 2 ] && printf "nameserver 1.1.1.1\nnameserver 8.8.8.8\n" > /etc/resolv.conf'
    case "$("$DK" inspect -f '{{.Config.Image}}' "$a" 2>/dev/null)" in
      alexgshaw/torch-pipeline-parallelism:*) shift; exec "$DK" exec -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 "$@" ;;
      alexgshaw/mailman:*) quiet "$DK" exec -u root "$a" mkdir -p /opt/pltest
        quiet "$DK" cp -q "$H/pltest_socklimit.py" "$a":/opt/pltest/ && { shift; exec "$DK" exec -e PYTHONPATH=/opt/pltest -e PYTEST_ADDOPTS="-p pltest_socklimit" "$@"; } ;;
      alexgshaw/qemu-startup:*|alexgshaw/qemu-alpine-ssh:*)
        quiet "$DK" exec -u root "$a" sh -c 'printf "Package: curl libcurl4 libnghttp2-14\nPin: release l=Debian-Security\nPin-Priority: -1\n" > /etc/apt/preferences.d/tb21-curl' ;;
    esac; break; done
elif [ "${1:-}" = exec ] && [ "${2:-}" = -i ] && [ "${3:-}" = -u ] && [ "${4:-}" = root ] && [[ "${5:-}" == plearn-tb-* ]]; then
  g=; [[ "${!#}" =~ ^kill\ -TERM\ --\ -([0-9]+)\  ]] && g=${BASH_REMATCH[1]}
  PL_DOCKER_BIN=$DK "$H/guard.sh" $$ "$5" $g < /dev/null > /dev/null 2>&1 &
fi
exec "$DK" "$@"
