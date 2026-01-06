#!/bin/bash
# Fetch variables from GCE Metadata
PROJECT_ID=$(curl -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/project/project-id)
BUCKET_NAME=$(curl -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/attributes/gcs-bucket)

# 1. Install gcsfuse
export DISTRO=$(lsb_release -c -s)
echo "deb https://packages.cloud.google.com/apt gcsfuse-$DISTRO main" | tee /etc/apt/sources.list.d/gcsfuse.list
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | apt-key add -
apt-get update && apt-get install -y gcsfuse

# 2. Setup paths matching your local_run.sh
mkdir -p /home/ubuntu/workspace/data

# 3. Mount the GCS bucket
gcsfuse --implicit-dirs $BUCKET_NAME/data /home/ubuntu/workspace/data
gcsfuse --implicit-dirs $BUCKET_NAME/example_configs /home/ubuntu/workspace/example_configs

# 4. Authenticate Docker to Artifact Registry
gcloud auth configure-docker us-central1-docker.pkg.dev --quiet

# 5. Run the container exactly like your local_run.sh
# We map the host's /home/ubuntu/workspace (which contains the GCS mount) into the container
docker run -d --gpus all \
  --ipc=host \
  --security-opt label=disable \
  -v /home/ubuntu/workspace:/home/ubuntu/workspace \
  --name pisces2-instance \
  -w /home/ubuntu/workspace \
  us-central1-docker.pkg.dev/$PROJECT_ID/pisces-containers/pisces2:latest
