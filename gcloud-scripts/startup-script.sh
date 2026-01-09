#!/bin/bash
  
# Install the NVidia Driver
sudo /opt/deeplearning/install-driver.sh

# 1. Fetch variables
PROJECT_ID=$(curl -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/project/project-id)
BUCKET_NAME=$(curl -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/attributes/gcs-bucket)

# 3. Install gcsfuse
export DISTRO=$(lsb_release -c -s)
echo "deb https://packages.cloud.google.com/apt gcsfuse-$DISTRO main" | tee /etc/apt/sources.list.d/gcsfuse.list
curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | apt-key add -
apt-get update && apt-get install -y gcsfuse

##################################################
# Find the user with UID 1001
user_line=$(grep -E '^[^:]+:[^:]+:1001' /etc/passwd)

if [ -z "$user_line" ]; then
  echo "Error: User with UID 1001 not found." >&2
  exit 1
fi

# Extract the username (first field)
TARGET_USER=$(echo "$user_line" | cut -d: -f1)

# Now you have the username in $TARGET_USER
echo "Found user: $TARGET_USER"

# Get the UID and GID (although you already know them) - for completeness:
TARGET_UID=$(getent passwd "$TARGET_USER" | cut -d: -f3)
TARGET_GID=$(getent passwd "$TARGET_USER" | cut -d: -f4)
##################################################

# 4. Setup paths
mkdir -p /home/$TARGET_USER/workspace/data
mkdir -p /home/$TARGET_USER/workspace/example_configs
mkdir -p /home/$TARGET_USER/workspace/results
chown $TARGET_UID:$TARGET_GID /home/$TARGET_USER/workspace/results

# 5. Config Changes
sed -i 's/#user_allow_other/user_allow_other/g' /etc/fuse.conf

# 6. Mount GCS
gcsfuse -o allow_other --implicit-dirs --only-dir \
  "data" \
  $BUCKET_NAME \
  /home/$TARGET_USER/workspace/data

gcsfuse -o allow_other --implicit-dirs --only-dir \
  "example_configs" \
  $BUCKET_NAME \
  /home/$TARGET_USER/workspace/example_configs

# gcsfuse -o allow_other --implicit-dirs --only-dir \
#   "results" \
#   $BUCKET_NAME \
#   /home/$TARGET_USER/workspace/data/results \
#   --uid $TARGET_UID \
#   --gid $TARGET_GID


# 7. Configure Docker & Runtime
# We only do this NOW, after we are sure the driver is loaded.
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

# Make scripts to help launch docker 
# Note that /home/pisces/workspace is configured in the Dockerfile as the container-internal location for work.
# TODO: somehow read ./launch_docker.sh in here, so this command is dynamic.
echo """
#!/bin/bash

docker run -it --rm --gpus all --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864  \
    -v $PWD:/home/pisces/workspace \
    --name pisces2-instance \
    us-central1-docker.pkg.dev/$PROJECT_ID/pisces-containers/pisces2:latest \
    /bin/bash

  """ > /home/$TARGET_USER/launch_docker.sh
chmod +x /home/$TARGET_USER/launch_docker.sh

echo """#!/bin/bash

# unix seconds
export TIMESTAMP=$(date +%s)

# copies .../workspace/results into gs://pisces-data/<unix seconds>/results
gcloud storage cp -r /home/eric/workspace/results gs://$BUCKET_NAME/$TIMESTAMP/
""" > /home/$TARGET_USER/results_sync.sh
chmod +x /home/$TARGET_USER/results_sync.sh

# 8. Authenticate & Run
gcloud auth configure-docker us-central1-docker.pkg.dev --quiet

docker pull us-central1-docker.pkg.dev/$PROJECT_ID/pisces-containers/pisces2:latest