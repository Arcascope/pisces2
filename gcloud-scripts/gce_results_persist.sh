#!/bin/bash
# This should live and be run inside /home/$USER/workspace.

export BUCKET_NAME=pisces-data

gcloud storage cp -r $PWD/results gs://$BUCKET_NAME/results