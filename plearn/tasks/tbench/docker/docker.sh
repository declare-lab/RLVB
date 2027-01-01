#!/usr/bin/env bash
# Limit individual output files and CPU thread oversubscription. No daemon changes.
set -eu
docker_bin="${PL_DOCKER_BIN:-docker}"
if [[ ${1:-} == run ]]; then
    shift
    extra=()
    for arg in "$@"; do
        case "$arg" in
            alexgshaw/pytorch-model-recovery:*|alexgshaw/hf-model-inference:*|alexgshaw/mteb-retrieve:*|alexgshaw/sam-cell-seg:*|alexgshaw/torch-pipeline-parallelism:*)
                extra=(-e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1) ;;
        esac
    done
    exec "$docker_bin" run --ulimit fsize=60000000000:60000000000 "${extra[@]}" "$@"
fi
exec "$docker_bin" "$@"
