#!/bin/bash

echo "WARNING!!! This command will totally reset the Pisces2 caches (./feature_cache) and results directories (./results)."
echo "This action is irreversible."
echo -n "Type 'delete' to proceed: "
read input

if [ "$input" = "delete" ]; then
    echo "Deleting ./results and ./feature_cache..."
    rm -rf ./results ./feature_cache
    echo "Done."
else
    echo "Aborting."
    exit 1
fi