#!/bin/zsh

export PROJECT_ID=$(gcloud config get-value project)
export BUCKET_NAME="pisces-data"

export VERSION=$(date +%s)

gcloud beta compute instance-templates create pisces-l4-template-v$VERSION \
    --project=pisces-475014 \
    --machine-type=g2-standard-4 \
    --network-interface=network=default,network-tier=PREMIUM,stack-type=IPV4_ONLY \
    --instance-template-region=us-east1 \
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