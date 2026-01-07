#!/bin/bash

# 1. Fetch variables
PROJECT_ID=$(curl -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/project/project-id)
BUCKET_NAME=$(curl -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/attributes/gcs-bucket)

# 3. Install gcsfuse
export DISTRO=$(lsb_release -c -s)
echo "deb https://packages.cloud.google.com/apt gcsfuse-$DISTRO main" | tee /etc/apt/sources.list.d/gcsfuse.list
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | apt-key add -
apt-get update && apt-get install -y gcsfuse

# 4. Setup paths
mkdir -p /home/ubuntu/workspace/data
mkdir -p /home/ubuntu/workspace/example_configs

# 5. Config Changes
sed -i 's/#user_allow_other/user_allow_other/g' /etc/fuse.conf

# 6. Mount GCS
gcsfuse -o allow_other --implicit-dirs --only-dir "data" $BUCKET_NAME /home/ubuntu/workspace/data
gcsfuse -o allow_other --implicit-dirs --only-dir "example_configs" $BUCKET_NAME /home/ubuntu/workspace/example_configs

# 7. Configure Docker & Runtime
# We only do this NOW, after we are sure the driver is loaded.
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

# 8. Authenticate & Run
gcloud auth configure-docker us-central1-docker.pkg.dev --quiet

docker run -d --gpus all \
  --ipc=host \
  --security-opt label=disable \
  -v /home/ubuntu/workspace:/home/ubuntu/workspace \
  --name pisces2-instance \
  -w /home/ubuntu/workspace \
  us-central1-docker.pkg.dev/$PROJECT_ID/pisces-containers/pisces2:latest