"""
Modern Tabular Deep Learning Architectures (PyTorch)
----------------------------------------------------
1. FTTransformerRegressor: Feature Tokenizer + Multi-Head Self-Attention Transformer
   (Gorishniy et al., NeurIPS 2021 / 2024-2026 tabular DL benchmark).
2. TabGatedNetRegressor: Sequential Sparse-Attention Feature-Masking Gated Network
   (TabNet-style multi-step attention + Gated Linear Unit residual blocks).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class TabularPreprocessor:
    """Fits RobustScaler on numerical columns and integer vocab maps on categoricals."""

    def __init__(self, num_cols: List[str], cat_cols: List[str]) -> None:
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.scaler = RobustScaler()
        self.num_medians: Dict[str, float] = {}
        self.cat_maps: Dict[str, Dict[str, int]] = {}
        self.cat_cardinalities: List[int] = []

    def fit(self, df) -> "TabularPreprocessor":
        num_arr = df[self.num_cols].copy()
        for c in self.num_cols:
            med = float(num_arr[c].median())
            self.num_medians[c] = med
            num_arr[c] = num_arr[c].fillna(med)
        self.scaler.fit(num_arr.values.astype(np.float32))

        self.cat_maps = {}
        self.cat_cardinalities = []
        for c in self.cat_cols:
            uniq = sorted(df[c].astype(str).unique().tolist())
            # 0 reserved for unknown categories at inference/spatial holdout
            self.cat_maps[c] = {v: i + 1 for i, v in enumerate(uniq)}
            self.cat_cardinalities.append(len(uniq) + 1)
        return self

    def transform(self, df) -> Tuple[np.ndarray, np.ndarray]:
        num_arr = df[self.num_cols].copy()
        for c in self.num_cols:
            num_arr[c] = num_arr[c].fillna(self.num_medians[c])
        x_num = self.scaler.transform(num_arr.values.astype(np.float32))
        x_num = np.clip(x_num, -10.0, 10.0).astype(np.float32)

        x_cat = np.zeros((len(df), len(self.cat_cols)), dtype=np.int64)
        for j, c in enumerate(self.cat_cols):
            cmap = self.cat_maps[c]
            x_cat[:, j] = df[c].astype(str).map(lambda s: cmap.get(s, 0)).values
        return x_num, x_cat


class GEGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class TransformerBlock(nn.Module):
    def __init__(self, d_token: int, n_heads: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_token)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_token, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_token * 4),
            GEGLU(),
            nn.Dropout(dropout),
            nn.Linear(d_token * 2, d_token),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.norm1(x)
        attn_out, attn_weights = self.attn(h, h, h, need_weights=True, average_attn_weights=True)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class FTTransformerNet(nn.Module):
    def __init__(
        self,
        n_num: int,
        cat_cardinalities: List[int],
        d_token: int = 48,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_num = n_num
        self.num_weight = nn.Parameter(torch.empty(n_num, d_token))
        self.num_bias = nn.Parameter(torch.empty(n_num, d_token))
        nn.init.kaiming_uniform_(self.num_weight, a=math.sqrt(5))
        nn.init.zeros_(self.num_bias)

        self.cat_embeds = nn.ModuleList(
            [nn.Embedding(card, d_token) for card in cat_cardinalities]
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_token, n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.GELU(),
            nn.Linear(d_token, 1),
        )

    def forward(
        self, x_num: torch.Tensor, x_cat: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        # Numerical tokenization: (B, n_num, d_token)
        num_tokens = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
        cat_tokens = torch.stack(
            [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeds)], dim=1
        )
        bsz = x_num.size(0)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat([cls_tokens, num_tokens, cat_tokens], dim=1)

        last_attn = None
        for blk in self.blocks:
            tokens, last_attn = blk(tokens)

        cls_out = tokens[:, 0, :]
        pred = self.head(cls_out).squeeze(-1)
        if return_attn and last_attn is not None:
            # CLS token attention weights across all feature tokens (excluding CLS itself)
            return pred, last_attn[:, 0, 1:]
        return pred


class GLUBranch(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim * 2)
        self.bn = nn.BatchNorm1d(out_dim * 2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.bn(self.fc(x)))
        a, b = h.chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class TabGatedNet(nn.Module):
    """Multi-step attentive feature-masking Gated Residual Network (TabNet-inspired)."""

    def __init__(
        self,
        n_num: int,
        cat_cardinalities: List[int],
        cat_embed_dim: int = 8,
        hidden_dim: int = 128,
        n_steps: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.cat_embeds = nn.ModuleList(
            [nn.Embedding(card, cat_embed_dim) for card in cat_cardinalities]
        )
        in_dim = n_num + len(cat_cardinalities) * cat_embed_dim
        self.in_norm = nn.BatchNorm1d(in_dim)
        self.n_steps = n_steps

        self.step_attns = nn.ModuleList(
            [nn.Linear(in_dim if i == 0 else hidden_dim, in_dim) for i in range(n_steps)]
        )
        self.step_transforms = nn.ModuleList(
            [
                nn.Sequential(
                    GLUBranch(in_dim, hidden_dim, dropout),
                    GLUBranch(hidden_dim, hidden_dim, dropout),
                )
                for _ in range(n_steps)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        cats = torch.cat([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeds)], dim=-1)
        x = self.in_norm(torch.cat([x_num, cats], dim=-1))

        agg = 0.0
        state = x
        prior_scales = torch.ones_like(x)
        for s in range(self.n_steps):
            logits = self.step_attns[s](state) * prior_scales
            mask = F.softmax(logits, dim=-1)
            prior_scales = prior_scales * (1.2 - mask).clamp(min=0.05)
            masked_x = x * mask
            h = self.step_transforms[s](masked_x)
            agg = agg + F.relu(h)
            state = h

        return self.head(agg).squeeze(-1)


@dataclass
class DLTrainConfig:
    epochs: int = 10
    batch_size: int = 1024
    lr: float = 2.5e-3
    weight_decay: float = 1e-4
    patience: int = 3
    seed: int = 42


def train_tabular_dl(
    model: nn.Module,
    x_num_tr: np.ndarray,
    x_cat_tr: np.ndarray,
    y_tr: np.ndarray,
    x_num_val: Optional[np.ndarray] = None,
    x_cat_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    cfg: DLTrainConfig = DLTrainConfig(),
    device: str = "cpu",
) -> Tuple[nn.Module, List[dict]]:
    set_seed(cfg.seed)
    model = model.to(device)
    t_num = torch.from_numpy(x_num_tr).to(device)
    t_cat = torch.from_numpy(x_cat_tr).to(device)
    t_y = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    n_samples = len(x_num_tr)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    loss_fn = nn.HuberLoss(delta=0.5)

    best_loss = float("inf")
    best_state = None
    no_improve = 0
    history = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        tr_losses = []
        for start in range(0, n_samples, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            if len(idx) < 4:
                continue
            opt.zero_grad()
            pred = model(t_num[idx], t_cat[idx])
            loss = loss_fn(pred, t_y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_losses.append(float(loss.item()))
        scheduler.step()

        val_loss = float(np.mean(tr_losses))
        if x_num_val is not None and x_cat_val is not None and y_val is not None:
            val_preds = predict_tabular_dl(model, x_num_val, x_cat_val, batch_size=2048, device=device)
            val_loss = float(np.sqrt(np.mean((y_val - val_preds) ** 2)))

        history.append({"epoch": epoch, "train_loss": float(np.mean(tr_losses)), "val_metric": val_loss})
        print(f"    Epoch {epoch:02d}/{cfg.epochs} | train_loss={history[-1]['train_loss']:.4f} | val_rmse_log={val_loss:.4f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_tabular_dl(
    model: nn.Module,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    batch_size: int = 4096,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    t_num = torch.from_numpy(x_num).to(device)
    t_cat = torch.from_numpy(x_cat).to(device)
    preds = []
    for start in range(0, len(x_num), batch_size):
        preds.append(model(t_num[start : start + batch_size], t_cat[start : start + batch_size]).cpu().numpy())
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def extract_ft_attention(
    model: FTTransformerNet,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    batch_size: int = 2048,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    t_num = torch.from_numpy(x_num).to(device)
    t_cat = torch.from_numpy(x_cat).to(device)
    attns = []
    for start in range(0, len(x_num), batch_size):
        _, w = model(t_num[start : start + batch_size], t_cat[start : start + batch_size], return_attn=True)
        attns.append(w.cpu().numpy())
    return np.concatenate(attns, axis=0)
