import torch
from torch import nn
from torch.nn import functional as F
from dataclasses import dataclass

@dataclass
class VITConfig:
    num_frames: int = 3
    num_patches: int = (224 // 14) ** 2
    block_size: int = num_frames * num_patches

    dino_dim: int = 384  # from the repo of dinov2
    action_dim: int = 10
    proprio_dim: int = 10
    embd_dim: int = dino_dim + action_dim + proprio_dim

    n_layer: int = 6
    n_head: int = 16
    head_dim: int = 64
    mlp_dim: int = 2048
    attn_dropout: float = 0.1


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        inner_dim = config.n_head * config.head_dim
        self.qkv = nn.Linear(config.embd_dim, 3 * inner_dim, bias=False)
        self.proj = nn.Linear(inner_dim, config.embd_dim)
        self.n_head, self.head_dim, self.attn_dropout = config.n_head, config.head_dim, config.attn_dropout

    def forward(self, x, mask):
        B, T, C = x.size()
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.attn_dropout)
        y = y.transpose(1, 2).reshape(B, T, -1)
        y = self.proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc = nn.Linear(config.embd_dim, config.mlp_dim)
        self.proj = nn.Linear(config.mlp_dim, config.embd_dim)

    def forward(self, x):
        x = self.fc(x)
        x = F.gelu(x)
        x = self.proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.embd_dim)
        self.attn = Attention(config)
        self.ln_2 = nn.LayerNorm(config.embd_dim)
        self.mlp = MLP(config)

    def forward(self, x, mask):
        x = x + self.attn(self.ln_1(x), mask=mask)
        x = x + self.mlp(self.ln_2(x))
        return x


class VIT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.wpe = nn.Embedding(config.block_size, config.embd_dim)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.embd_dim)

        causal_mask = torch.tril(torch.ones(config.num_frames, config.num_frames, dtype=torch.bool))
        patch_mask = torch.ones(config.num_patches, config.num_patches, dtype=torch.bool)
        mask = torch.kron(causal_mask, patch_mask)[None, None, :, :]
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.size() # (B, T=window_size * num_patches, embd_dim)
        pos_embd = self.wpe(torch.arange(0, T, device=x.device))  # (T, C)
        x = x + pos_embd

        for block in self.blocks:
            x = block(x, mask=self.mask[:, :, :T, :T])

        x = self.ln_f(x)
        return x


def predictor_vit():
    config = VITConfig()
    return VIT(config)
