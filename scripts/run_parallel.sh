#!/usr/bin/env bash
# Trains several models on two GPUs so both are busy the whole time:
#   1. `m2vtrain embed` computes the teacher embeddings of ALL configs in one pass, split across both GPUs.
#   2. One queue per GPU (CUDA_VISIBLE_DEVICES=0 / 1) then trains the runs side by side from the warm cache.
# Usage: ./scripts/run_parallel.sh --gpu0 "configs/arctic-edu/standard-512.json configs/arctic-edu/small-256.json" \
#                                  --gpu1 "configs/arctic-edu/max-1024.json" [--skip-embed]
# Start it detached through `scripts/server.sh start-arctic`. Queues end early once runs/queue.stop exists.
set -uo pipefail
cd "$(dirname "$0")/.."
gpu0="" gpu1="" embed=1
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu0) gpu0=$2; shift 2 ;;
    --gpu1) gpu1=$2; shift 2 ;;
    --skip-embed) embed=0; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
# shellcheck disable=SC2206
all=($gpu0 $gpu1)
[ ${#all[@]} -gt 0 ] || { echo "error: no configs given" >&2; exit 2; }
if [ "$embed" = 1 ]; then
  echo "$(date -Is) embed ${all[*]} (both GPUs)"
  .venv/bin/python -m m2vtrain embed "${all[@]}" || { echo "$(date -Is) FAILED embed"; exit 1; }
fi
[ -e runs/queue.stop ] && { echo "$(date -Is) stopped after embed"; exit 0; }
pids=()
if [ -n "$gpu0" ]; then
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=0 ./scripts/run_queue.sh $gpu0 > runs/queue-parallel-gpu0.log 2>&1 &
  pids+=($!); echo "$(date -Is) GPU 0 queue (PID $!): $gpu0"
fi
if [ -n "$gpu1" ]; then
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=1 ./scripts/run_queue.sh $gpu1 > runs/queue-parallel-gpu1.log 2>&1 &
  pids+=($!); echo "$(date -Is) GPU 1 queue (PID $!): $gpu1"
fi
wait "${pids[@]}"
echo "$(date -Is) all queues done"
