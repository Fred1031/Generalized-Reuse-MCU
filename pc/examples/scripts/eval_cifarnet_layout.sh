#!/bin/bash
# Evaluate a CifarNet checkpoint written by train_cifarnet_layout.sh.
# Usage: MODEL_PATH=../EXP/Cifarnet-<time>/weights.pt LAYOUT=0,2 bash eval_cifarnet_layout.sh

MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to a weights.pt produced by train_cifarnet_layout.sh}
DATASET_DIR=../../data
LAYOUT=${LAYOUT:-0,2}

python ../eval_model.py \
  --model_path=${MODEL_PATH} \
  --dataset_path=${DATASET_DIR} \
  --model_name=CifarNet \
  --batch_size=100 \
  --trec=0,1 \
  --L=5,10 \
  --H=15,10 \
  --layout=${LAYOUT} \
  --tiling_factor=2,2 \
  --gpu=0
