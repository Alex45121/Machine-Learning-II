"""The two unpruned baseline models: a patch Transformer and a plain MLP.

    from src.models import ModelConfig, build_model, prunable_linears

Both models take a batch of shape (batch, channels, length), as returned by
src.data, and return class logits of shape (batch, n_classes).

Design rules, so that all five pruning methods can work on the same model:

1. Every layer that does real work is an nn.Linear. SNACK and PyTorch's 2:4
   sparsity only replace nn.Linear, so attention is written with four nn.Linear
   layers (q, k, v, out) instead of nn.MultiheadAttention, which keeps its
   q/k/v weights in one raw parameter that neither method can swap out.
2. The repeated blocks live in `model.blocks` (an nn.ModuleList) and every block
   maps width -> width. Removing whole layers (method 5) is then just deleting
   entries from that list; the shapes still fit.
3. `prunable_linears(model)` lists the layers the methods may prune: the linear
   layers inside the blocks. The first layer (`embed`) and the classifier (`head`)
   stay dense, because their sizes depend on the dataset (e.g. 2 classes) and
   are not multiples of 64, which 2:4 needs.
4. Keep `width` a multiple of 64 and `mlp_ratio` a whole number: then every
   prunable layer has both sizes divisible by 64 (2:4 in fp16 needs that).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_KINDS: tuple[str, ...] = ("transformer", "mlp")


@dataclass
class ModelConfig:
    """Everything needed to rebuild a model; saved inside every checkpoint."""

    kind: str  # "transformer" or "mlp"
    n_channels: int
    length: int  # series length after padding (must be divisible by patch_len)
    n_classes: int
    width: int = 128  # hidden size of every block
    depth: int = 4  # number of blocks
    patch_len: int = 16  # time steps per patch (Transformer only); 16 won the 11 Dec sweep
    n_heads: int = 4  # attention heads (Transformer only)
    mlp_ratio: int = 4  # feed-forward size = mlp_ratio * width (Transformer only)
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.kind not in MODEL_KINDS:
            raise ValueError(f"kind must be one of {MODEL_KINDS}, got {self.kind!r}")
        if self.kind == "transformer":
            if self.length % self.patch_len:
                raise ValueError(
                    f"length {self.length} is not divisible by patch_len {self.patch_len}; "
                    f"load the data with pad_to_multiple={self.patch_len}"
                )
            if self.width % self.n_heads:
                raise ValueError(f"width {self.width} is not divisible by n_heads {self.n_heads}")


# --------------------------------------------------------------------------- Transformer


class Attention(nn.Module):
    """Multi-head self-attention built from four nn.Linear layers."""

    def __init__(self, width: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads  # read at every forward, so pruning heads can lower it
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape

        def heads(t: torch.Tensor) -> torch.Tensor:
            # (b, n, h * d) -> (b, h, n, d); d is taken from the tensor, not stored
            return t.view(b, n, self.n_heads, -1).transpose(1, 2)

        q, k, v = heads(self.q(x)), heads(self.k(x)), heads(self.v(x))
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out(y.transpose(1, 2).reshape(b, n, -1))


class FeedForward(nn.Module):
    def __init__(self, width: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-norm block: x + attention(norm(x)), then x + feed-forward(norm(x))."""

    def __init__(self, width: int, n_heads: int, mlp_ratio: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = Attention(width, n_heads, dropout)
        self.norm2 = nn.LayerNorm(width)
        self.ff = FeedForward(width, mlp_ratio * width, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x)))
        return x + self.drop(self.ff(self.norm2(x)))


class PatchTransformer(nn.Module):
    """Cuts each series into patches, embeds them, runs Transformer blocks, averages, classifies.

    (batch, C, L) -> patches (batch, L/P, C*P) -> embed (batch, L/P, width)
    -> blocks -> mean over patches -> head -> (batch, n_classes)
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        n_patches = cfg.length // cfg.patch_len
        self.embed = nn.Linear(cfg.n_channels * cfg.patch_len, cfg.width)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, cfg.width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg.width, cfg.n_heads, cfg.mlp_ratio, cfg.dropout)
            for _ in range(cfg.depth)
        )
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.n_classes)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        b, c, length = x.shape
        p = self.config.patch_len
        # (b, c, n, p) -> (b, n, c, p) -> (b, n, c * p)
        return x.view(b, c, length // p, p).permute(0, 2, 1, 3).reshape(b, length // p, c * p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(self.patchify(x)) + self.pos
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h).mean(dim=1))


# --------------------------------------------------------------------------- MLP


class MLPBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.fc = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(F.relu(self.fc(x)))


class MLP(nn.Module):
    """Plain MLP on the flattened series: embed -> depth x (width -> width) -> head."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embed = nn.Linear(cfg.n_channels * cfg.length, cfg.width)
        self.blocks = nn.ModuleList(MLPBlock(cfg.width, cfg.dropout) for _ in range(cfg.depth))
        self.head = nn.Linear(cfg.width, cfg.n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.embed(x.flatten(1)))
        for block in self.blocks:
            h = block(h)
        return self.head(h)


# --------------------------------------------------------------------------- helpers


def build_model(cfg: ModelConfig) -> nn.Module:
    return PatchTransformer(cfg) if cfg.kind == "transformer" else MLP(cfg)


def prunable_linears(model: nn.Module) -> dict[str, nn.Linear]:
    """The nn.Linear layers inside `model.blocks`, by name, e.g. 'blocks.0.attn.q'.

    These are the layers every method prunes; `embed` and `head` stay dense.
    """
    return {
        f"blocks.{name}": module
        for name, module in model.blocks.named_modules()
        if isinstance(module, nn.Linear)
    }


def count_params(model: nn.Module, only_prunable: bool = False) -> int:
    if only_prunable:
        return sum(m.weight.numel() for m in prunable_linears(model).values())
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path: str | Path, model: nn.Module, **extra) -> Path:
    """Save the config and weights; `extra` (dataset, seed, metrics, ...) is stored too."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.config), "state_dict": model.state_dict(), **extra}, path)
    return path


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu"):
    """Rebuild the model from a checkpoint. Returns (model, checkpoint dict)."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt
