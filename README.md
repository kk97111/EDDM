# Anonymous Minimal Code Release

This repository contains a minimal implementation for a diffusion-based sequential recommendation method.

It only keeps the code needed for:

- the **main model** (`eddm`)
- the **main model** (`main_model`)
- the **ablation variants**
  - `wo_diffusion`
  - `continual_diffusion`
  - `mask_diffusion`
  - `swap_diffusion`

## Folder Structure

```text
repo_root/
├── README.md
├── requirements.txt
├── train.py
├── data.py
├── model.py
├── utils.py
├── run_main.sh
└── run_ablations.sh
```

## Data Format

Please refer to data at [Google Drive link](https://drive.google.com/file/d/1fsQUa92UV9_MqcGKqDhK9Sh4JrlbblLZ/view?usp=drive_link), we follow the exact data used in [Fading to Grow: Growing Preference Ratios via Preference Fading Discrete Diffusion for Recommendation] (Neuips 2026).

Each dataset directory should contain:

```text
your_dataset/
├── train_data.df
├── val_data.df
└── test_data.df
```

Each `.df` file should be a pickled pandas `DataFrame` with the following columns:

- `seq`: padded historical item sequence
- `len_seq`: valid sequence length
- `next`: target next item

Example:

```python
import pandas as pd

df = pd.DataFrame(
    {
        "seq": [[1, 3, 7, 99], [5, 2, 99, 99]],
        "len_seq": [3, 2],
        "next": [8, 6],
    }
)
df.to_pickle("train_data.df")
```

Here `99` is the padding token, and the model item vocabulary size should be `99`.

## Install

```bash
pip install -r requirements.txt
```

## Run The Main Model

```bash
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
```

## Run Ablations

`train.py` supports the following modes:

- `main_model`: the full proposed model
- `wo_diffusion`: remove the diffusion objective
- `continual_diffusion`: replace discrete fading with Gaussian embedding noise
- `mask_diffusion`: replace sequence-level fading with uniform masking
- `swap_diffusion`: replace sequence-level fading with uniform item swapping

Example:

```bash
python train.py \
  --dataset_name sample_dataset \
  --dataset_dir ./datasets/sample_dataset \
  --mode mask_diffusion \
  --item_num 1000 \
  --seq_len 20
```

## Mode Mapping

- `main_model`: full method
- `wo_diffusion`: recommendation-only training
- `continual_diffusion`: Gaussian embedding corruption
- `mask_diffusion`: uniform masking corruption
- `swap_diffusion`: uniform item replacement corruption

Backward-compatible aliases such as `eddm`, `ours`, `gaussian_noise`, `uniform_corruption`, and `uniform_change` are also accepted.

## Output

Each run prints evaluation metrics and saves a JSON summary under:

```text
outputs/<dataset_name>/<mode>.json
```

## Notes

- This release focuses on the core training and ablation logic only.
- It intentionally excludes legacy scripts, checkpoints, logs, figures, and non-essential experiments.
- If your dataset uses a different padding token or item indexing scheme, pass the correct `--item_num`.
