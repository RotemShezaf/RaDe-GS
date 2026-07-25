#!/bin/bash

# Script to train Gaussian Splatting model and extract mesh
# Usage: bash train_and_extract_mesh.sh <texture_name> <surface> <level>
# Example: bash train_and_extract_mesh.sh colors Saddle 2

# Check if arguments are provided
if [ "$#" -lt 3 ]; then
    echo "Usage: bash train_and_extract_mesh.sh <texture_name> <surface> <level>"
    echo "Example: bash train_and_extract_mesh.sh colors Saddle 2"
    exit 1
fi

TEXTURE_NAME=$1
SURFACE=$2
LEVEL=$3

# Construct paths
BASE_DIR="/home/rotem.shezaf/RaDe-GS/TrainData/Polynomial/SyntheticColmapData"
DATASET_DIR="${BASE_DIR}/${TEXTURE_NAME}_texture/${SURFACE}/level_$(printf "%02d" ${LEVEL})"
OUTPUT_DIR="${DATASET_DIR}/output"

echo "=========================================="
echo "Training Gaussian Splatting Model"
echo "=========================================="
echo "Dataset: ${DATASET_DIR}"
echo "Output: ${OUTPUT_DIR}"
echo ""

python train.py -s "${DATASET_DIR}" -m "${OUTPUT_DIR}" -w

# Check if training was successful
if [ $? -ne 0 ]; then
    echo "Training failed! Exiting..."
    exit 1
fi

echo ""
echo "=========================================="
echo "Extracting Mesh with Tetrahedra"
echo "=========================================="
echo ""

python mesh_extract_tetrahedra.py -s "${DATASET_DIR}" -m "${OUTPUT_DIR}" --eval

# Check if mesh extraction was successful
if [ $? -ne 0 ]; then
    echo "Mesh extraction failed!"
    exit 1
fi

echo ""
echo "=========================================="
echo "Pipeline completed successfully!"
echo "Results saved to: ${OUTPUT_DIR}"
echo "=========================================="
