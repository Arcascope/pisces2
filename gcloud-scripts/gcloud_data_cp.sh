#!/bin/zsh

BUCKET_NAME="pisces-data"
# Upload the three specific directories
gcloud storage cp -r $PWD/data/hf_cleaned gs://$BUCKET_NAME/data/
gcloud storage cp -r $PWD/data/walch_et_al gs://$BUCKET_NAME/data/
gcloud storage cp -r $PWD/data/hf_healthy gs://$BUCKET_NAME/data/
