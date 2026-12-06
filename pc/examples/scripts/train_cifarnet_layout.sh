#!/bin/bash
# Train CifarNet on CIFAR-10 with Conv2d_TREC on conv2 (--L 5,10 --H 15,10).
# Run from pc/examples/scripts/; LAYOUT is one layout ID per conv layer, e.g. LAYOUT=0,2.

TRAIN_DIR=../EXP
DATASET_DIR=../../data
LAYOUT=${LAYOUT:-0,2}

python ../train_model.py \
  --checkpoint_path=${TRAIN_DIR} \
  --dataset_path=${DATASET_DIR} \
  --model_name=Cifarnet \
  --epochs=40 \
  --batch_size=10 \
  --learning_rate=0.001 \
  --momentum=0.95 \
  --weight_decay=0.0001 \
  --grad_clip=5 \
  --step=15 \
  --trec=0,1 \
  --L=5,10 \
  --H=15,10 \
  --layout=${LAYOUT} \
  --tiling_factor=2,2 \
  --gpu=0
