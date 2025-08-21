#!/bin/bash
TF_GPU_ALLOCATOR=cuda_malloc_async ./warning_grep.sh python scripts/pisces2_scoring.py