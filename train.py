import argparse
import os
from typing import Dict

import torch
from torch import optim
from tqdm import tqdm

from data import get_dataloaders
from model import SequentialRecModel
from utils import evaluate, plackett_luce_sampling, save_json, set_seed


MODE_ALIASES = {
    "main_model": "main_model",
    "eddm": "main_model",
    "ours": "main_model",
    "wo_diffusion": "wo_diffusion",
    "base": "wo_diffusion",
    "continual_diffusion": "continual_diffusion",
    "gaussian_noise": "continual_diffusion",
    "mask_diffusion": "mask_diffusion",
    "uniform_corruption": "mask_diffusion",
    "swap_diffusion": "swap_diffusion",
    "uniform_change": "swap_diffusion",
}


def select_monitor_key(metrics: Dict[str, float]) -> str:
    for key in ("NDCG@10", "NDCG@5", "NDCG@20"):
        if key in metrics:
            return key
    ndcg_keys = sorted([key for key in metrics if key.startswith("NDCG@")])
    if not ndcg_keys:
        raise ValueError("No NDCG metric found in evaluation output.")
    return ndcg_keys[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal training and ablation script")
    parser.add_argument("--dataset_name", type=str, default="dataset")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--mode", type=str, default="main_model", choices=sorted(MODE_ALIASES.keys()))
    parser.add_argument("--item_num", type=int, default=None)
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--max_step", type=int, default=5)
    parser.add_argument("--trade_off", type=float, default=1.0)
    parser.add_argument("--corruption_ratio", type=float, default=0.1)
    parser.add_argument("--noise_scale", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output_dir", type=str, default="outputs")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def prepare_diffusion_scores(seq_len: int, alpha: float, device: torch.device) -> torch.Tensor:
    scores = torch.exp(-alpha * torch.arange(seq_len + 1, dtype=torch.float32, device=device))
    return torch.flip(scores, dims=[0])


def compute_loss(
    model: SequentialRecModel,
    batch: Dict[str, torch.Tensor],
    mode: str,
    diffusion_scores: torch.Tensor,
    max_step: int,
    trade_off: float,
    corruption_ratio: float,
    noise_scale: float,
    device: torch.device,
) -> torch.Tensor:
    seq = batch["seq"].to(device)
    next_item = batch["next"].to(device)
    batch_size = seq.shape[0]

    if mode == "main_model":
        s_batch = diffusion_scores.repeat(batch_size, 1)
        perm = plackett_luce_sampling(s_batch)
        num_steps = min(max_step, seq.shape[1])
        step = torch.randint(1, num_steps + 1, size=(batch_size,), device=device)
        seq_target = torch.cat([seq, next_item.unsqueeze(1)], dim=1)
        x1 = torch.gather(seq_target, dim=1, index=perm)
        s1 = torch.gather(s_batch, dim=1, index=perm)
        rec_loss = model.calculate_recommendation_loss(seq, next_item)
        diff_loss = model.calculate_diffusion_loss(x1, s1, step)
        return rec_loss + trade_off * diff_loss

    if mode == "wo_diffusion":
        return model.calculate_recommendation_loss(seq, next_item)

    if mode == "swap_diffusion":
        random_items = torch.randint(low=0, high=model.item_num, size=seq.shape, device=device)
        mask = (torch.rand(seq.shape, device=device) < corruption_ratio).bool()
        seq_replace = torch.where(mask, random_items, seq)
        return model.calculate_recommendation_loss(seq_replace, next_item)

    if mode == "mask_diffusion":
        padding_items = torch.full_like(seq, fill_value=model.padding_idx)
        mask = (torch.rand(seq.shape, device=device) < corruption_ratio).bool()
        seq_replace = torch.where(mask, padding_items, seq)
        return model.calculate_recommendation_loss(seq_replace, next_item)

    if mode == "continual_diffusion":
        noise = noise_scale * torch.randn(
            seq.shape[0],
            seq.shape[1],
            model.hidden_size,
            device=device,
        )
        return model.calculate_recommendation_loss(seq, next_item, noise=noise)

    raise ValueError(f"Unsupported mode: {mode}")


def main() -> None:
    args = parse_args()
    mode = MODE_ALIASES[args.mode]
    device = resolve_device(args.device)
    set_seed(args.seed)

    train_loader, val_loader, test_loader, inferred_stats = get_dataloaders(
        args.dataset_dir,
        args.batch_size,
    )

    item_num = inferred_stats["item_num"] if args.item_num is None else args.item_num
    seq_len = inferred_stats["seq_len"] if args.seq_len is None else args.seq_len
    diffusion_scores = prepare_diffusion_scores(seq_len, args.alpha, device)

    model = SequentialRecModel(
        item_num=item_num,
        seq_len=seq_len,
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val_score = float("-inf")
    best_test_metrics = None
    patience_count = 0
    monitor_key = None

    print(
        f"Training model | dataset={args.dataset_name} | mode={mode} | "
        f"item_num={item_num} | seq_len={seq_len} | device={device}"
    )

    for epoch in tqdm(range(1, args.epochs + 1), desc="Training"):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            loss = compute_loss(
                model=model,
                batch=batch,
                mode=mode,
                diffusion_scores=diffusion_scores,
                max_step=args.max_step,
                trade_off=args.trade_off,
                corruption_ratio=args.corruption_ratio,
                noise_scale=args.noise_scale,
                device=device,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / max(len(train_loader), 1)
        val_metrics = evaluate(model, val_loader, device)
        test_metrics = evaluate(model, test_loader, device)
        if monitor_key is None:
            monitor_key = select_monitor_key(val_metrics)

        print(
            f"Epoch {epoch:03d} | "
            f"loss={avg_loss:.6f} | "
            f"val {monitor_key}={val_metrics[monitor_key]:.6f} | "
            f"test {monitor_key}={test_metrics[monitor_key]:.6f}"
        )

        if val_metrics[monitor_key] > best_val_score:
            best_val_score = val_metrics[monitor_key]
            best_test_metrics = test_metrics
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= args.patience:
                break

    if best_test_metrics is None:
        raise RuntimeError("Training finished without producing evaluation metrics.")

    result = {
        "dataset_name": args.dataset_name,
        "dataset_dir": args.dataset_dir,
        "mode": mode,
        "seed": args.seed,
        "item_num": item_num,
        "seq_len": seq_len,
        "alpha": args.alpha,
        "max_step": args.max_step,
        "trade_off": args.trade_off,
        "best_test_metrics": best_test_metrics,
    }

    output_path = os.path.join(args.output_dir, args.dataset_name, f"{mode}.json")
    save_json(output_path, result)

    print("Best test metrics:")
    for name, value in best_test_metrics.items():
        print(f"  {name}: {value:.6f}")
    print(f"Saved summary to {output_path}")


if __name__ == "__main__":
    main()
