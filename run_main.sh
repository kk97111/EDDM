#!/bin/bash

python train.py \
  --dataset_name sample_dataset \
  --dataset_dir ./datasets/sample_dataset \
  --mode main_model \
  --item_num 1000 \
  --seq_len 20 \
  --alpha 0.2 \
  --max_step 5 \
  --trade_off 1.0 \
  --epochs 50 \
  --batch_size 256 \
  --lr 1e-3
