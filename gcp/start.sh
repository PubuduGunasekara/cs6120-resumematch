#!/bin/bash
# Starts (or creates, on first run) the GCP VM and brings the app up.
# One command, so the VM is never left running by accident and is
# always up when it's needed. A T4 VM costs about $0.50 an hour.
#
# Fill in these four values before first use:
set -e
PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
ZONE="${GCP_ZONE:-us-east1-d}"
INSTANCE_NAME="${GCP_INSTANCE_NAME:-resumematch-demo}"
MACHINE_TYPE="n1-standard-4"
GPU_TYPE="nvidia-tesla-t4"

EXISTS=$(gcloud compute instances list --project="$PROJECT_ID" --filter="name=$INSTANCE_NAME" --format="value(name)" || true)

if [ -z "$EXISTS" ]; then
  echo "Creating $INSTANCE_NAME (this only happens once)..."
  gcloud compute instances create "$INSTANCE_NAME" \
    --project="$PROJECT_ID" --zone="$ZONE" \
    --machine-type="$MACHINE_TYPE" \
    --accelerator="type=$GPU_TYPE,count=1" \
    --maintenance-policy=TERMINATE \
    --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
    --boot-disk-size=100GB --tags=http-server
  echo "VM created. SSH in once and follow docs/deployment.md (Docker, NVIDIA Container Toolkit, index, .env)."
else
  echo "Starting existing instance $INSTANCE_NAME..."
  gcloud compute instances start "$INSTANCE_NAME" --project="$PROJECT_ID" --zone="$ZONE"
fi

echo ""
echo "The containers restart on their own when the VM starts (restart: unless-stopped)."
echo "The first analysis after a start loads the model and is slow; run one before a demo."
echo "Set up once (see docs/deployment.md), the site is on port 80 of the VM:"
echo "  docker compose -f docker-compose.gcp.yml -f docker-compose.demo.yml up --build -d"
echo "The tag http-server lets the project's default-allow-http firewall rule reach port 80."
echo ""
echo "A T4 VM costs about \$0.50 an hour. Run ./gcp/stop.sh when you are done."
