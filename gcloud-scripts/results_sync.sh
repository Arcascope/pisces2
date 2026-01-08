#!/bin/bash

export BUCKET_NAME=pisces-data

# copies results into gs://pisces-data/results
gcloud storage cp -r /home/eric/workspace/results gs://$BUCKET_NAME