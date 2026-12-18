#!/usr/bin/env bash
# EC2 Spot training wrapper: sync shards from S3 -> train (--resume) -> final sync & shutdown.
#
# Usage:
#   BUCKET=my-cellogpt-bucket CONFIG=configs/train_15m_aws.yaml bash scripts/aws/run_train_job.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

: "${BUCKET:?Set BUCKET=<your-s3-bucket>}"
export BUCKET
export PREFIX="${PREFIX:-cello-gpt}"
export CELLOGPT_S3_BUCKET="${BUCKET}"
CONFIG="${CONFIG:-configs/train_15m_aws.yaml}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# Register mandatory final-sync + auto-shutdown trap BEFORE doing any work
# shellcheck source=scripts/aws/shutdown_trap.sh
source "${SCRIPT_DIR}/shutdown_trap.sh"

mkdir -p data/shards checkpoints logs

echo "[run_train_job] Pulling shards from s3://${BUCKET}/${PREFIX}/shards/..."
aws s3 sync "s3://${BUCKET}/${PREFIX}/shards/" data/shards/ --only-show-errors

echo "[run_train_job] Checking for existing checkpoint in S3..."
aws s3 cp "s3://${BUCKET}/${PREFIX}/checkpoints/latest.pt" checkpoints/latest.pt --only-show-errors || true
aws s3 cp "s3://${BUCKET}/${PREFIX}/logs/train_metrics.jsonl" logs/train_metrics.jsonl --only-show-errors || true

echo "[run_train_job] Starting training: ${PYTHON_BIN} scripts/train.py --config ${CONFIG} --resume"
"${PYTHON_BIN}" scripts/train.py \
  --config "${CONFIG}" \
  --resume \
  --s3-bucket "${BUCKET}"

echo "[run_train_job] Training completed cleanly."
