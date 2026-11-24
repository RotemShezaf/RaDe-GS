#!/bin/bash
# agent_after_chain.sh — wait until a train_and_eval_chain.sh log reports
# "CHAIN DONE" (or its process chain died), then start ONE more sweep agent on
# this allocation with the CPU workers the finished training freed.
# plan_sphere_icml_experiments_2026-11-16.md (GPU-sharing schedule, fourgpu QOS).
# Usage: nohup bash scripts/sphere_mesh/iso_log/sweep/agent_after_chain.sh <chain_log> <SWEEP> [--workers 40] > <log> 2>&1 &
set -eo pipefail
CHAIN_LOG="$1"; SWEEP="$2"; shift 2
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
echo "[after-chain] $(date '+%F %T') waiting on $CHAIN_LOG"
while ! grep -q "CHAIN DONE" "$CHAIN_LOG" 2>/dev/null; do
  # stop waiting if no chain process is alive on this host any more
  if ! pgrep -f "train_and_eval_chain.sh" >/dev/null; then
    echo "[after-chain] chain process gone without CHAIN DONE — starting the agent anyway"; break
  fi
  sleep 120
done
echo "[after-chain] $(date '+%F %T') launching extra agent"
exec bash scripts/sphere_mesh/iso_log/sweep/launch_agent.sh "$SWEEP" "$@"
