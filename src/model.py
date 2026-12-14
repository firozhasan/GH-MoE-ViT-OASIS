# -*- coding: utf-8 -*-
"""
GH-MoE ViT : Gated Hybrid Mixture-of-Experts Vision Transformer.

Input -> PatchEmbedding -> [ Local Window Attention
                             -> Monitor token (global summary)
                             -> Monitor-Gated Global Attention
                             -> SwiGLU Gating Network -> MoE (Top-2, differentiable, load-balanced) ]  x depth
       -> Local-Global Feature Fusion -> Classification Head
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# --------------------------------------------------------------------- embedding
class PatchEmbedding(nn.Module):
    def __init__(self, in_ch=3, img_size=128, patch=16, dim=192):
        super().__init__()
        self.grid = img_size // patch
        self.n_patches = self.grid ** 2
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, dim))
        self.monitor = nn.Parameter(torch.zeros(1, 1, dim))          # global summary token
        self.mon_pos = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.pos, std=.02)
        nn.init.trunc_normal_(self.monitor, std=.02)

    def forward(self, x):
        x = self.proj(x)                                             # B,D,g,g
        x = rearrange(x, "b d h w -> b (h w) d") + self.pos          # B,N,D
        mon = self.monitor.expand(x.size(0), -1, -1) + self.mon_pos  # B,1,D
        return x, mon


# --------------------------------------------------------------------- attention
class MHSA(nn.Module):
    def __init__(self, dim, heads, drop=0.):
        super().__init__()
        self.h = heads; self.dh = dim // heads; self.scale = self.dh ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x, ctx=None):
        ctx = x if ctx is None else ctx
        B, Nq, D = x.shape; Nk = ctx.size(1)
        q = self.qkv(x)[..., :D]
        kv = self.qkv(ctx)[..., D:]
        k, v = kv[..., :D], kv[..., D:]
        q = rearrange(q, "b n (h d) -> b h n d", h=self.h)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.h)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.h)
        a = (q @ k.transpose(-2, -1)) * self.scale
        a = a.softmax(-1)
        o = rearrange(a @ v, "b h n d -> b n (h d)")
        return self.drop(self.proj(o))


class LocalWindowAttention(nn.Module):
    """Partition the patch grid into non-overlapping windows; attend within each."""
    def __init__(self, dim, heads, grid, window=4, drop=0.):
        super().__init__()
        self.grid = grid; self.w = window
        self.attn = MHSA(dim, heads, drop)

    def forward(self, x):                                            # B,N,D  (N = grid*grid)
        B, N, D = x.shape; g, w = self.grid, self.w
        x = rearrange(x, "b (gh gw) d -> b gh gw d", gh=g, gw=g)
        x = rearrange(x, "b (nh w1) (nw w2) d -> (b nh nw) (w1 w2) d", w1=w, w2=w)
        x = self.attn(x)
        x = rearrange(x, "(b nh nw) (w1 w2) d -> b (nh w1) (nw w2) d",
                      b=B, nh=g // w, nw=g // w, w1=w, w2=w)
        return rearrange(x, "b gh gw d -> b (gh gw) d")


# --------------------------------------------------------------------- SwiGLU / MoE
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden, out=None, drop=0.):
        super().__init__()
        out = out or dim
        self.w12 = nn.Linear(dim, hidden * 2)
        self.wo = nn.Linear(hidden, out)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.wo(F.silu(a) * b))


class MoE(nn.Module):
    """N expert FFNs, differentiable Top-2 routing, Switch-style load-balancing loss."""
    def __init__(self, dim, n_experts=4, ffn_mult=2.0, top_k=2, drop=0.):
        super().__init__()
        h = int(dim * ffn_mult)
        self.n, self.k = n_experts, top_k
        self.gate = SwiGLU(dim, h, out=n_experts)                    # SwiGLU gating network
        self.experts = nn.ModuleList([SwiGLU(dim, h, drop=drop) for _ in range(n_experts)])

    def forward(self, x):                                            # B,N,D
        B, N, D = x.shape
        logits = self.gate(x)                                        # B,N,E
        probs = logits.softmax(-1)
        topv, topi = probs.topk(self.k, dim=-1)                      # B,N,k
        topv = topv / (topv.sum(-1, keepdim=True) + 1e-9)            # renormalise the k weights
        # dense compute (small E), then combine by a top-k mask -> fully differentiable
        outs = torch.stack([e(x) for e in self.experts], dim=-2)     # B,N,E,D
        mask = torch.zeros_like(probs).scatter_(-1, topi, topv)      # B,N,E  (0 outside top-k)
        y = (outs * mask.unsqueeze(-1)).sum(-2)                      # B,N,D
        # load-balancing aux loss (Switch Transformer, Eq. 4)
        me = probs.mean(dim=(0, 1))                                  # mean router prob per expert
        hard = torch.zeros_like(probs).scatter_(-1, topi, 1.0)
        ce = hard.mean(dim=(0, 1))                                   # fraction of tokens per expert
        aux = self.n * (me * ce).sum()
        return y, aux, topi


# --------------------------------------------------------------------- block
class GHMoEBlock(nn.Module):
    """ablation switches (defaults = full GH-MoE block):
       gate=False     -> g = 1, the global pass is added ungated (monitor still read, used by the head)
       moe=False      -> dense SwiGLU FFN with n_experts x the expert width (parameter-matched, no router)
       fusion=False   -> X_l = X_glob + FFN(X_glob), no local-global concatenation / W_f
       monitor=False  -> no monitor token at all (implies g = 1; the head uses the mean token only)"""
    def __init__(self, dim, heads, grid, window, n_experts, ffn_mult, drop=0.,
                 gate=True, moe=True, fusion=True, monitor=True):
        super().__init__()
        self.use_gate, self.use_moe, self.use_fusion, self.use_monitor = gate and monitor, moe, fusion, monitor
        self.n1 = nn.LayerNorm(dim); self.local = LocalWindowAttention(dim, heads, grid, window, drop)
        if monitor:
            self.n2 = nn.LayerNorm(dim); self.mon_read = MHSA(dim, heads, drop)     # monitor reads globally
        if self.use_gate:
            self.gate_proj = nn.Linear(dim, dim)                                    # monitor -> gate vector
        self.n3 = nn.LayerNorm(dim); self.glob = MHSA(dim, heads, drop)         # monitor-gated global attn
        self.n4 = nn.LayerNorm(dim)
        if moe:
            self.moe = MoE(dim, n_experts, ffn_mult, drop=drop)
        else:
            self.ffn = SwiGLU(dim, int(dim * ffn_mult) * n_experts, drop=drop)
        if fusion:
            self.fuse = nn.Linear(dim * 2, dim)                                     # local-global fusion

    def forward(self, x, mon):
        local = x + self.local(self.n1(x))                                      # local window attention
        if self.use_monitor:
            mon = mon + self.mon_read(self.n2(mon), self.n2(local))             # global summary into monitor
        glob = self.glob(self.n3(local))
        if self.use_gate:
            glob = torch.sigmoid(self.gate_proj(mon)) * glob                    # B,1,D monitor gate
        g = local + glob                                                        # (monitor-gated) global attention
        if self.use_moe:
            moe_out, aux, route = self.moe(self.n4(g))
        else:
            moe_out, aux, route = self.ffn(self.n4(g)), g.new_zeros(()), None
        g = g + moe_out
        x = self.fuse(torch.cat([local, g], dim=-1)) if self.use_fusion else g  # local-global feature fusion
        return x, mon, aux, route


# --------------------------------------------------------------------- model
class GHMoEViT(nn.Module):
    def __init__(self, num_classes, in_ch=3, img_size=128, patch=16, dim=192,
                 depth=6, heads=3, window=4, n_experts=4, ffn_mult=2.0, drop=0.1):
        super().__init__()
        self.embed = PatchEmbedding(in_ch, img_size, patch, dim)
        g = self.embed.grid
        assert g % window == 0, f"grid {g} not divisible by window {window}"
        self.blocks = nn.ModuleList([
            GHMoEBlock(dim, heads, g, window, n_experts, ffn_mult, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head_fuse = nn.Linear(dim * 2, dim)                               # fuse monitor + mean(patch)
        self.head = nn.Linear(dim, num_classes)
        self._last_tokens = None                                              # for Grad-CAM
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, return_aux=True):
        x, mon = self.embed(x)
        aux_total = x.new_zeros(())
        for blk in self.blocks:
            x, mon, aux, _ = blk(x, mon)
            aux_total = aux_total + aux
        x = self.norm(x)
        self._last_tokens = x                                                 # B,N,D
        feat = self.head_fuse(torch.cat([mon.squeeze(1), x.mean(1)], dim=-1))  # local-global fusion for head
        logits = self.head(feat)
        if return_aux:
            return logits, aux_total / max(len(self.blocks), 1)
        return logits


def build_model(num_classes, img_size=128, **kw):
    return GHMoEViT(num_classes=num_classes, img_size=img_size, **kw)
