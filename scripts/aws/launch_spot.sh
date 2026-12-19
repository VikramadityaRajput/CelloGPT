#!/usr/bin/env bash
# Launch an EC2 Spot GPU instance (g6.xlarge or g5.xlarge) to run CelloGPT training.
#
# Prerequisites:
#   1. Shards uploaded:  aws s3 sync data/shards/ s3://$BUCKET/cello-gpt/shards/
#   2. Budget alarms set at $10 and $25 in AWS Budgets.
#   3. IAM Instance Profile with S3 read/write access to s3://$BUCKET/cello-gpt/*.
#
# Usage:
#   BUCKET=my-bucket REPO_URL=https://github.com/<user>/CelloGPT.git \
#     IAM_PROFILE=CelloGPTSpotRole KEY_NAME=my-key \
#     bash scripts/aws/launch_spot.sh

set -euo pipefail

: "${BUCKET:?Set BUCKET=<your-s3-bucket>}"
: "${REPO_URL:?Set REPO_URL=<git-clone-url>}"
: "${IAM_PROFILE:?Set IAM_PROFILE=<ec2-instance-profile-name>}"

REGION="${REGION:-us-east-2}"
INSTANCE_TYPE="${INSTANCE_TYPE:-g6.xlarge}"     # 1x NVIDIA L4 24GB (~$0.54-0.63/hr Spot in us-east-2)
MARKET="${MARKET:-spot}"                        # "spot" or "on-demand"
MAX_SPOT_PRICE="${MAX_SPOT_PRICE:-0.75}"        # hard ceiling $/hr (spot only)
EBS_SIZE_GB="${EBS_SIZE_GB:-75}"                # DLAMI root snapshot minimum is 75GB (deleted on termination)
CONFIG="${CONFIG:-configs/train_15m_aws.yaml}"
PREFIX="${PREFIX:-cello-gpt}"
KEY_NAME="${KEY_NAME:-}"

echo "[launch_spot] Resolving latest AWS Deep Learning PyTorch GPU AMI in ${REGION}..."
AMI_ID="${AMI_ID:-$(aws ssm get-parameter \
  --region "${REGION}" \
  --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
  --query "Parameter.Value" \
  --output text)}"
echo "[launch_spot] AMI: ${AMI_ID}"

USER_DATA_FILE="$(mktemp)"
trap 'rm -f "${USER_DATA_FILE}"' EXIT

cat > "${USER_DATA_FILE}" <<EOF
#!/usr/bin/env bash
set -euxo pipefail
exec > >(tee /var/log/cellogpt-userdata.log | logger -t cellogpt -s 2>/dev/console) 2>&1

export BUCKET="${BUCKET}"
export PREFIX="${PREFIX}"
export CONFIG="${CONFIG}"
export AUTO_SHUTDOWN=1

_userdata_trap() {
  local code=\$?
  trap - EXIT ERR INT TERM
  aws s3 cp /var/log/cellogpt-userdata.log "s3://${BUCKET}/${PREFIX}/logs/userdata.log" --only-show-errors || true
  if [[ "\${AUTO_SHUTDOWN}" == "1" ]]; then
    sudo shutdown -h now || true
  fi
  exit "\${code}"
}
trap _userdata_trap EXIT ERR INT TERM

cd /home/ubuntu
if [[ ! -d CelloGPT ]]; then
  git clone "${REPO_URL}" CelloGPT
fi
cd CelloGPT

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:/home/ubuntu/.local/bin:\${PATH}"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .

PYTHON_BIN="/home/ubuntu/CelloGPT/.venv/bin/python" bash scripts/aws/run_train_job.sh
EOF

KEY_ARGS=()
if [[ -n "${KEY_NAME}" ]]; then
  KEY_ARGS=(--key-name "${KEY_NAME}")
fi

MARKET_ARGS=()
if [[ "${MARKET}" == "spot" ]]; then
  MARKET_ARGS=(--instance-market-options "MarketType=spot,SpotOptions={MaxPrice=${MAX_SPOT_PRICE},SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}")
  echo "[launch_spot] Launching Spot ${INSTANCE_TYPE} (max \$${MAX_SPOT_PRICE}/hr, ${EBS_SIZE_GB}GB gp3, terminate-on-shutdown)..."
else
  echo "[launch_spot] Launching On-Demand ${INSTANCE_TYPE} (${EBS_SIZE_GB}GB gp3, terminate-on-shutdown)..."
fi

INSTANCE_ID="$(aws ec2 run-instances \
  --region "${REGION}" \
  --image-id "${AMI_ID}" \
  --instance-type "${INSTANCE_TYPE}" \
  ${MARKET_ARGS[@]+"${MARKET_ARGS[@]}"} \
  --instance-initiated-shutdown-behavior terminate \
  --iam-instance-profile "Name=${IAM_PROFILE}" \
  --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=${EBS_SIZE_GB},VolumeType=gp3,DeleteOnTermination=true}" \
  --user-data "file://${USER_DATA_FILE}" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=cello-gpt-train},{Key=Project,Value=cello-gpt}]" \
  ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} \
  --query "Instances[0].InstanceId" \
  --output text)"

echo "[launch_spot] Launched ${MARKET} instance: ${INSTANCE_ID} in ${REGION}"
echo "[launch_spot] Monitor S3 logs with: aws s3 cp s3://${BUCKET}/${PREFIX}/logs/train_metrics.jsonl -"
