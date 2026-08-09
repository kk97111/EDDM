import torch
from torch import nn
from torch.nn.init import xavier_normal_
import torch.nn.functional as F


class LayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.cuda.amp.autocast(enabled=False):
            x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight[None, None, :]


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_in: int, d_hid: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Conv1d(d_in, d_hid, 1)
        self.w_2 = nn.Conv1d(d_hid, d_in, 1)
        self.layer_norm = nn.LayerNorm(d_in)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        output = x.transpose(1, 2)
        output = self.w_2(F.relu(self.w_1(output)))
        output = output.transpose(1, 2)
        output = self.dropout(output)
        return self.layer_norm(output + residual)


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, num_units: int, num_heads: int, dropout_rate: float):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.linear_q = nn.Linear(hidden_size, num_units)
        self.linear_k = nn.Linear(hidden_size, num_units)
        self.linear_v = nn.Linear(hidden_size, num_units)
        self.dropout = nn.Dropout(dropout_rate)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        q = self.linear_q(queries)
        k = self.linear_k(keys)
        v = self.linear_v(keys)

        split_size = self.hidden_size // self.num_heads
        q = torch.cat(torch.split(q, split_size, dim=2), dim=0)
        k = torch.cat(torch.split(k, split_size, dim=2), dim=0)
        v = torch.cat(torch.split(v, split_size, dim=2), dim=0)

        attn = torch.bmm(q, k.transpose(1, 2)) / (self.hidden_size ** 0.5)

        key_mask = torch.sign(torch.abs(keys.sum(dim=-1))).repeat(self.num_heads, 1)
        key_mask = key_mask.unsqueeze(1).repeat(1, queries.shape[1], 1)
        padding = torch.ones_like(attn) * (-2 ** 32 + 1)
        attn = torch.where(torch.eq(key_mask, 0), padding, attn)

        diag_vals = torch.ones_like(attn[0, :, :])
        tril = torch.tril(diag_vals)
        causality_mask = tril.unsqueeze(0).repeat(attn.shape[0], 1, 1)
        causality_paddings = torch.ones_like(causality_mask) * (-2 ** 32 + 1)
        attn = torch.where(torch.eq(causality_mask, 0), causality_paddings, attn)

        attn = self.softmax(attn)

        query_mask = torch.sign(torch.abs(queries.sum(dim=-1))).repeat(self.num_heads, 1)
        query_mask = query_mask.unsqueeze(-1).repeat(1, 1, keys.shape[1])
        attn = self.dropout(attn * query_mask)

        output = torch.bmm(attn, v)
        output = torch.cat(torch.split(output, output.shape[0] // self.num_heads, dim=0), dim=2)
        return output + queries


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, dim, n_heads, dropout)
        self.norm2 = LayerNorm(dim)
        self.mlp = PositionwiseFeedForward(dim, dim, dropout)
        self.norm3 = LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.attn(self.norm1(x), x)
        ff_out = self.mlp(self.norm2(attn_out))
        return self.norm3(ff_out)


class SequentialRecModel(nn.Module):
    def __init__(
        self,
        item_num: int,
        seq_len: int,
        hidden_size: int = 256,
        num_heads: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.item_num = item_num
        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self.padding_idx = item_num

        self.input_embedding = nn.Embedding(item_num + 1, hidden_size, padding_idx=self.padding_idx)
        self.output_embedding = nn.Embedding(item_num + 1, hidden_size, padding_idx=self.padding_idx)
        self.encoder = SelfAttentionBlock(hidden_size, num_heads, dropout=dropout)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)

    def encode_sequence(self, item_seq: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        seq_emb = self.input_embedding(item_seq)
        if noise is not None:
            seq_emb = seq_emb + noise
        return self.encoder(seq_emb)

    def forward_eval(self, item_seq: torch.Tensor) -> torch.Tensor:
        session_emb = self.encode_sequence(item_seq)[:, -1, :]
        score = torch.matmul(session_emb, self.output_embedding.weight.transpose(0, 1))
        return self.mask_seen_items(score, item_seq)

    def calculate_recommendation_loss(
        self,
        item_seq: torch.Tensor,
        next_item: torch.Tensor,
        noise: torch.Tensor = None,
    ) -> torch.Tensor:
        session_emb = self.encode_sequence(item_seq, noise=noise)[:, -1, :]
        logits = torch.matmul(session_emb, self.output_embedding.weight.t())
        return F.cross_entropy(logits, next_item)

    def calculate_diffusion_loss(self, x1: torch.Tensor, s1: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        batch_size, total_len = x1.shape
        feat_len = total_len - step
        x_feat = torch.full_like(x1, self.padding_idx)

        for row in range(batch_size):
            start = int(step[row].item())
            keep = int(feat_len[row].item())
            x_feat[row, start:] = x1[row, :keep]

        session_emb = self.encode_sequence(x_feat)[:, -1, :]
        logits = torch.matmul(session_emb, self.output_embedding.weight.t())[:, : self.item_num]
        soft_labels = self.build_soft_label(x1, s1, step)[:, : self.item_num]
        log_probs = F.log_softmax(logits, dim=-1)
        return -(soft_labels * log_probs).sum(-1).mean()

    def build_soft_label(self, x1: torch.Tensor, s1: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        batch_size, total_len = x1.shape
        inv_s1 = 1.0 / s1.clamp(min=1e-9)

        arange_tensor = torch.arange(total_len, device=x1.device).expand_as(x1)
        split_point = (total_len - step).unsqueeze(1)

        feature_mask = arange_tensor < split_point
        label_mask = arange_tensor >= split_point

        sum_inv_s1_features = (inv_s1 * feature_mask.float()).sum(dim=1, keepdim=True)
        final_weights = (inv_s1 + sum_inv_s1_features) * label_mask.float()

        batch_index = torch.arange(batch_size, device=x1.device).unsqueeze(1).expand_as(x1)
        label_batch_index = batch_index[label_mask]
        label_items = x1[label_mask]
        label_weights = final_weights[label_mask]

        soft_labels = torch.zeros(batch_size, self.item_num + 1, device=x1.device)
        soft_labels.index_put_((label_batch_index, label_items), label_weights)
        soft_labels = soft_labels / (soft_labels.sum(-1, keepdim=True) + 1e-8)
        return soft_labels

    def mask_seen_items(self, score: torch.Tensor, item_seq: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros_like(score, dtype=torch.bool)
        safe_item_seq = item_seq.clamp(max=self.padding_idx)
        mask.scatter_(1, safe_item_seq, True)
        masked_score = score.masked_fill(mask, -float("inf"))
        masked_score[:, self.padding_idx] = -float("inf")
        return masked_score
