# Google Cloud Deployment

> **Note:** This deployment method requires a working Docker installation and `gcloud` CLI configured with an active project.

## Setup

1. Build a Docker image on Google Container Registry:

   ```shell
   ./build_gcp.sh
   ```

2. Create a VM template with the pisces2 image:

   ```shell
   ./gcloud-scripts/make-pisces-vm-template.sh
   ```

3. Upload datasets and JSON configurations to Google Cloud Storage:

   ```shell
   ./gcloud-scripts/gcloud_data_cp.sh
   ```

   This uploads to a bucket called `pisces-data` in your active project. Edit the script to use a different bucket name.

## Running Experiments

1. Start a VM instance from the template.
2. SSH into the VM.
3. Launch the Docker container:

   ```shell
   /home/<user>/launch_docker.sh
   ```

   This mounts `/home/<user>/workspace/` into the container at `/home/pisces/workspace/`.

4. Run experiments from inside the container as usual (e.g., `python run_config.py -j ...`).
