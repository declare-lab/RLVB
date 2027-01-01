#!/bin/bash
# guard.sh PID CONTAINER [GROUP]. Watches ONE helper step of the harness (docker exec, client process PID). Does nothing when it ends in time, and nothing when the container is not stuck at its own memory limit.
# On a machine whose swap is full, a container that fills its memory neither swaps nor gets a kill from the kernel: it reads its program files again and again, and the
# harness's own steps in it (stop a timed-out command, read its output) hang for minutes and the run is lost without a grade. The same for all methods and tasks. The task's limits do not change.
p=$1 c=$2 g=${3:-} W=$(dirname "$(readlink -f "$0")") DK=${PL_DOCKER_BIN:-docker} LOG=${PL_TB_GUARD_LOG:-$HOME/.cache/plearn/tbench-guard.log}; mkdir -p "$(dirname "$LOG")"; t0=$SECONDS; tag=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
on() { [ -e /proc/$p ] && [[ "$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)" == *"$c"* ]]; }
until_s() { while [ $((SECONDS-t0)) -lt $1 ]; do sleep 3; on || exit 0; done; }
stuck() { local d=/sys/fs/cgroup/system.slice/docker-$id.scope m x f; m=$(cat $d/memory.current) x=$(cat $d/memory.max) f=$(sed -n 's/^full avg10=\([0-9]*\).*/\1/p' $d/memory.pressure) || return 1; [ "$x" != max ] && [ $((m*100/x)) -ge 90 ] && [ "$f" -ge 10 ]; }
act() { echo "$(date '+%F %T') $c after $((SECONDS-t0)) s: $(timeout 60 "$DK" run --rm --network none --pid=container:$c --cap-drop ALL --cap-add KILL --security-opt no-new-privileges --memory 256m -v $W/kill.py:/k.py:ro python:3.12-alpine python3 -I /k.py "$@" 2>&1 | tail -1)" >> "$LOG"; }
until_s ${GUARD_STOP:-30}; id=$("$DK" inspect -f '{{.Id}}' "$c") || exit 0
[ -n "$g" ] && stuck && act stop $g
until_s ${GUARD_OOM:-75}
for i in 1 2 3 4 5 6 7 8; do on || exit 0; stuck && act oom; until_s $((SECONDS-t0+20)); done
