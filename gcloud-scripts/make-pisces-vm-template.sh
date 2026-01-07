#!/bin/zsh

export PROJECT_ID=$(gcloud config get-value project)
export BUCKET_NAME="pisces-data"

gcloud beta compute instance-templates create pisces-l4-template-v3-20260106-215456 \
    --project=pisces-475014 \
    --machine-type=g2-standard-4 \
    --network-interface=network=default,network-tier=PREMIUM,stack-type=IPV4_ONLY \
    --instance-template-region=us-east1 
    --maintenance-policy=TERMINATE \
    --provisioning-model=STANDARD \
    --instance-termination-action=STOP \
    --max-run-duration=7200s \
    --host-error-timeout-seconds=300 \
    --service-account=951363810155-compute@developer.gserviceaccount.com \
    --scopes=https://www.googleapis.com/auth/cloud-platform \
    --accelerator=count=1,type=nvidia-l4 \
    --create-disk=auto-delete=yes,boot=yes,device-name=persistent-disk-0,image=projects/ml-images/global/images/c0-deeplearning-common-cu124-v20250325-debian-11-py310-conda,mode=rw,size=50,type=pd-balanced \
    --no-shielded-secure-boot \
    --shielded-vtpm \
    --shielded-integrity-monitoring \
    --reservation-affinity=any \
    --metadata=gcs-bucket=$BUCKET_NAME \
    --metadata-from-file=startup-script=./startup-script.sh

# gcloud beta compute instance-templates create pisces-l4-template-v3 \
#     --project=pisces-475014 \
#     --machine-type=g2-standard-4 \
#     --network-interface=network=default,network-tier=PREMIUM,stack-type=IPV4_ONLY \
#     --instance-template-region=us-east1\
#     --maintenance-policy=TERMINATE \
#     --provisioning-model=STANDARD \
#     --instance-termination-action=STOP \
#     --max-run-duration=7200s \
#     --host-error-timeout-seconds=300 \
#     --service-account=951363810155-compute@developer.gserviceaccount.com \
#     --scopes=https://www.googleapis.com/auth/cloud-platform \
#     --create-disk=auto-delete=yes,boot=yes,device-name=pisces-t4-boot,image=projects/deeplearning-platform-release/global/images/common-cu128-ubuntu-2204-nvidia-570-v20251230,mode=rw,size=50,type=pd-balanced \
#     --no-shielded-secure-boot \
#     --shielded-vtpm \
#     --shielded-integrity-monitoring \
#     --reservation-affinity=any \
#     --metadata=gcs-bucket=$BUCKET_NAME \
#     --metadata-from-file=startup-script=./startup-script.sh
