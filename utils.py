import json
import os
import random
from typing import Dict, List

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def plackett_luce_sampling(scores: torch.Tensor) -> torch.Tensor:
    exp_dist = torch.distributions.Exponential(rate=scores)
    arrival_time = exp_dist.sample()
    return torch.argsort(arrival_time, dim=1)


def calculate_hit_metrics(
    sorted_list: np.ndarray,
    topk: List[int],
    true_items: List[int],
    hit_purchase: List[float],
    ndcg_purchase: List[float],
) -> None:
    for idx, k in enumerate(topk):
        rec_list = sorted_list[:, -k:]
        for row, target in enumerate(true_items):
            if target in rec_list[row]:
                rank = k - np.argwhere(rec_list[row] == target)[0, 0]
                hit_purchase[idx] += 1.0
                ndcg_purchase[idx] += 1.0 / np.log2(rank + 1)


@torch.no_grad()
def evaluate(model: torch.nn.Module, data_loader, device: torch.device) -> Dict[str, float]:
    total = 0
    candidate_topk = [5, 10, 20]
    topk = [k for k in candidate_topk if k <= model.item_num]
    if not topk:
        topk = [model.item_num]
    hit_purchase = [0.0 for _ in topk]
    ndcg_purchase = [0.0 for _ in topk]

    model.eval()
    for batch in data_loader:
        history = batch["seq"].to(device)
        target = batch["next"].tolist()

        prediction = model.forward_eval(history)
        _, top_items = prediction.topk(max(topk), dim=1, largest=True, sorted=True)
        top_items = top_items.cpu().numpy()
        sorted_list = np.flip(top_items, axis=1)

        calculate_hit_metrics(sorted_list, topk, target, hit_purchase, ndcg_purchase)
        total += len(history)

    if total == 0:
        raise ValueError("No evaluation samples were processed.")

    metrics = {}
    for idx, k in enumerate(topk):
        metrics[f"HR@{k}"] = hit_purchase[idx] / total
        metrics[f"NDCG@{k}"] = ndcg_purchase[idx] / total
    return metrics


def save_json(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
