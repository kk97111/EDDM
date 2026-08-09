#!/bin/bash

DATASET_NAME="sample_dataset"
DATASET_DIR="./datasets/sample_dataset"
ITEM_NUM=1000
SEQ_LEN=20

for MODE in wo_diffusion continual_diffusion mask_diffusion swap_diffusion; do
  python train.py \
    --dataset_name "${DATASET_NAME}" \
    --dataset_dir "${DATASET_DIR}" \
    --mode "${MODE}" \
    --item_num "${ITEM_NUM}" \
    --seq_len "${SEQ_LEN}" \
    --epochs 50 \
    --batch_size 256 \
    --lr 1e-3
done
