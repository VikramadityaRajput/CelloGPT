#!/usr/bin/env bash
# Mandatory EXIT/ERR/INT/TERM trap for AWS Spot training jobs (PRD §6.3).
# Source this file from run_train_job.sh with BUCKET (and optional PREFIX) set.

set -euo pipefail

: "${BUCKET:?BUCKET env var must be set before sourcing shutdown_trap.sh}"
PREFIX="${PREFIX:-cello-gpt}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

_cello_cleanup() {
  local exit_code=$?
  # Disable recursive trapping during cleanup
  trap - EXIT ERR INT TERM
  echo "[shutdown_trap] Exiting (code=${exit_code}): syncing checkpoints and logs to s3://${BUCKET}/${PREFIX}/..."
  if [[ -d checkpoints ]]; then
    aws s3 sync checkpoints/ "s3://${BUCKET}/${PREFIX}/checkpoints/" --only-show-errors || true
  fi
  if [[ -f logs/train_metrics.jsonl ]]; then
    aws s3 cp logs/train_metrics.jsonl "s3://${BUCKET}/${PREFIX}/logs/train_metrics.jsonl" --only-show-errors || true
  fi
  if [[ "${AUTO_SHUTDOWN}" == "1" ]]; then
    echo "[shutdown_trap] Triggering instance shutdown (sudo shutdown -h now)..."
    sudo shutdown -h now || true
  else
    echo "[shutdown_trap] AUTO_SHUTDOWN=${AUTO_SHUTDOWN}; skipping shutdown."
  fi
  exit "${exit_code}"
}

trap _cello_cleanup EXIT ERR INT TERM
