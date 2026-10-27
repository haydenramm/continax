#!/bin/bash

# Sync venv with uv and then check for CUDA
echo "Syncing uv ..."
uv sync

echo "Checking CUDA availability ..."
uv run python3 ./scripts/find_cuda.py
sleep 2

# Run unittests to check behaviour.
echo "Running UNITTESTS ..."
sleep .5
uv run python3 -m unittest

# Perform a single run of the main script using the 1-epoch bypass to check for errors
uv run python3 main.py --bypass