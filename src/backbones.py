# -*- coding: utf-8 -*-
"""Fine-tunable backbones for the comparison study:
   vit    -> timm vit_small_patch16_224   (ImageNet-21k -> 1k)
   swin   -> timm swin_tiny_patch4_window7_224
   maxvit -> timm maxvit_tiny_tf_224
   hybrid -> Swin-Tiny feature extractor  +  GH-MoE blocks (monitor-gated global
             attention + SwiGLU-gated Top-2 MoE)  +  fused head   [customized]
"""
import torch
import torch.nn as nn
import timm
from einops import rearrange

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from model import GHMoEBlock, GHMoEViT, MHSA, SwiGLU

TIMM_NAMES = {
    "vit":         "vit_small_patch16_224",
    "swin":        "swin_tiny_patch4_window7_224",
    "maxvit":      "maxvit_tiny_tf_224",
    "resnet":      "resnet50",          # classic CNN baseline (non-attention)
    "efficientnet": "efficientnet_b0",  # compact/efficient CNN baseline
    "densenet":    "densenet121",       # densely-connected CNN baseline (common in medical imaging)
}


class SimpleCNN(nn.Module):
    """A small, from-scratch CNN: 5 conv-bn-relu-maxpool blocks + global average pool + linear
    head. No pretraining, no attention, no residual/dense connections — the plain-CNN 'floor'
    baseline: what raw performance looks like with none of the ingredients (transfer learning,
    attention, MoE) used by every other model in this study."""
    def __init__(self, num_classes, in_ch=3, base=32):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(
            block(in_ch, base),        # 224 -> 112
            block(base, base * 2),     # 112 -> 56
            block(base * 2, base * 4), # 56 -> 28
            block(base * 4, base * 8), # 28 -> 14
            block(base * 8, base * 8), # 14 -> 7
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.2)
        self.classifier = nn.Linear(base * 8, num_classes)

    def forward(self, x):
        f = self.features(x)
        p = self.drop(self.pool(f).flatten(1))
        return self.classifier(p)


def conv_stem(in_ch=3, dim=192):
    """Convolutional stem (Xiao et al., 'Early convolutions help transformers see better', 2021):
    four stride-2 3x3 conv-BN-ReLU layers + a 1x1 projection, overall stride 16, so it is a drop-in
    replacement for the 16x16 patchify convolution. Adds a locality/translation-equivariance bias."""
    chs = [in_ch, dim // 8, dim // 4, dim // 2, dim]
    layers = []
    for a, b in zip(chs[:-1], chs[1:]):
        layers += [nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
    layers.append(nn.Conv2d(dim, dim, 1))
    return nn.Sequential(*layers)


class HybridSwinGHMoE(nn.Module):
    """Pretrained Swin-Tiny stage-3 feature map (B,384,14,14) -> 2 GH-MoE blocks -> fused head."""
    def __init__(self, num_classes, dim=384, depth=2, heads=6, window=7,
                 n_experts=4, ffn_mult=2.0, drop=0.1, drop_path=0.0, **ablate):
        super().__init__()
        self.backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True,
                                          features_only=True, out_indices=(2,), drop_path_rate=drop_path)
        self.use_monitor = ablate.get("monitor", True)
        cin = self.backbone.feature_info.channels()[-1]                 # 384
        self.proj = nn.Conv2d(cin, dim, 1)
        self.grid = 14
        self.pos = nn.Parameter(torch.zeros(1, self.grid ** 2, dim))
        self.monitor = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.pos, std=.02); nn.init.trunc_normal_(self.monitor, std=.02)
        self.blocks = nn.ModuleList([
            GHMoEBlock(dim, heads, self.grid, window, n_experts, ffn_mult, drop, **ablate) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head_fuse = nn.Linear(dim * 2 if self.use_monitor else dim, dim)
        self.head = nn.Linear(dim, num_classes)
        self._last_tokens = None

    def group_params(self):
        bb = list(self.backbone.parameters())
        new = [p for n, p in self.named_parameters() if not n.startswith("backbone.")]
        return bb, new

    def forward(self, x, return_aux=True):
        f = self.backbone(x)[-1]                                        # B,H,W,C  (swin features_only -> channels-last)
        if f.shape[1] not in (self.proj.in_channels,):                 # ensure B,C,H,W
            f = f.permute(0, 3, 1, 2).contiguous()
        f = self.proj(f)                                               # B,dim,14,14
        t = rearrange(f, "b d h w -> b (h w) d") + self.pos
        mon = self.monitor.expand(t.size(0), -1, -1)
        aux = t.new_zeros(())
        for blk in self.blocks:
            t, mon, a, _ = blk(t, mon)
            aux = aux + a
        t = self.norm(t); self._last_tokens = t
        feat = self.head_fuse(torch.cat([mon.squeeze(1), t.mean(1)], dim=-1) if self.use_monitor else t.mean(1))
        logits = self.head(feat)
        return (logits, aux / max(len(self.blocks), 1)) if return_aux else logits


class DenseBlock(nn.Module):
    """standard pre-norm transformer block: global MHSA + dense SwiGLU FFN."""
    def __init__(self, dim, heads, hidden, drop=0.):
        super().__init__()
        self.n1 = nn.LayerNorm(dim); self.attn = MHSA(dim, heads, drop)
        self.n2 = nn.LayerNorm(dim); self.ffn = SwiGLU(dim, hidden, drop=drop)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ffn(self.n2(x))


def matched_hidden(dim=384, depth=2, n_experts=4, ffn_mult=2.0, heads=6, window=7):
    """dense-FFN width at which SwinDense has as many parameters as the Hybrid."""
    count = lambda m: sum(p.numel() for p in m.parameters())
    target = depth * count(GHMoEBlock(dim, heads, 14, window, n_experts, ffn_mult)) + dim * dim + dim  # + monitor & its head input
    fixed = count(DenseBlock(dim, heads, 1)) - (3 * dim + 2)          # block without the FFN-width-dependent part
    return int(round((target / depth - fixed) / (3 * dim + 2)))       # SwiGLU(dim, h) has h * (3 dim + 2) + dim params


class SwinDense(nn.Module):
    """Key control for the Hybrid: the same Swin-T stages 1-3, projection, positional embedding and head,
    but two *standard* transformer blocks (global attention + dense SwiGLU FFN) instead of the GH-MoE
    blocks, with no monitor token. The FFN width is chosen so that the parameter count matches the Hybrid."""
    def __init__(self, num_classes, dim=384, depth=2, heads=6, drop=0.1):
        super().__init__()
        self.backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True,
                                          features_only=True, out_indices=(2,))
        self.proj = nn.Conv2d(self.backbone.feature_info.channels()[-1], dim, 1); self.grid = 14
        self.pos = nn.Parameter(torch.zeros(1, self.grid ** 2, dim)); nn.init.trunc_normal_(self.pos, std=.02)
        h = matched_hidden(dim, depth)
        self.blocks = nn.ModuleList([DenseBlock(dim, heads, h, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head_fuse = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, num_classes)
        self._last_tokens = None

    group_params = HybridSwinGHMoE.group_params

    def forward(self, x):
        f = self.backbone(x)[-1]
        if f.shape[1] != self.proj.in_channels:
            f = f.permute(0, 3, 1, 2).contiguous()
        t = rearrange(self.proj(f), "b d h w -> b (h w) d") + self.pos
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t); self._last_tokens = t
        return self.head(self.head_fuse(t.mean(1)))


def llrd_groups(model, lr_head, lr_bb, decay=0.75, freeze_stages=1):
    """layer-wise LR decay over the Swin stages of the backbone (full timm Swin, or the Hybrid's
    features-only Swin); the patch embedding and stages < freeze_stages are frozen."""
    import re
    hybrid = hasattr(model, "backbone")
    n_st = 3 if hybrid else 4
    head, stages = [], {}
    for n, p in model.named_parameters():
        if (hybrid and not n.startswith("backbone.")) or (not hybrid and n.startswith("head")):
            head.append(p); continue
        m = re.search(r"layers[._](\d)", n)
        st = int(m.group(1)) if m else (-1 if "patch_embed" in n else n_st - 1)   # final norm -> last stage
        if st < freeze_stages:
            p.requires_grad_(False); continue
        stages.setdefault(st, []).append(p)
    return [{"params": head, "lr": lr_head}] + [{"params": ps, "lr": lr_bb * decay ** (n_st - 1 - st)}
                                                 for st, ps in sorted(stages.items())]


HYBRID_ABLATIONS = {"hybrid_nogate": dict(gate=False), "hybrid_dense": dict(moe=False),
                    "hybrid_nofusion": dict(fusion=False), "hybrid_nomonitor": dict(monitor=False)}


def build_arch(arch, num_classes, img_size=224):
    """returns (model, is_moe, gradcam_target_name)"""
    if arch == "swin_reg":                      # regularised fine-tuning: stochastic depth (+ LLRD / freezing in training)
        return timm.create_model(TIMM_NAMES["swin"], pretrained=True, num_classes=num_classes,
                                 drop_rate=0.1, drop_path_rate=0.2), False, "norm"
    if arch == "hybrid_reg":
        return HybridSwinGHMoE(num_classes, drop_path=0.2), True, "norm"
    if arch in HYBRID_ABLATIONS:                # MoE-free variants still return (logits, aux) with aux = 0
        return HybridSwinGHMoE(num_classes, **HYBRID_ABLATIONS[arch]), True, "norm"
    if arch == "swin_dense":
        return SwinDense(num_classes), False, "norm"
    if arch == "vit_tiny_conv":                 # conv-stem control: plain ViT-Tiny/16 (DeiT-Ti), scratch, same stem
        m = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=num_classes, drop_rate=0.1)
        m.patch_embed.proj = conv_stem(3, 192)
        return m, False, "blocks.11.norm1"
    if arch in TIMM_NAMES:
        m = timm.create_model(TIMM_NAMES[arch], pretrained=True, num_classes=num_classes,
                              drop_rate=0.1)
        tgt = {"vit": "norm", "swin": "norm", "maxvit": "norm", "resnet": "layer4",
              "efficientnet": "bn2", "densenet": "features.norm5"}[arch]
        return m, False, tgt
    if arch == "hybrid":
        return HybridSwinGHMoE(num_classes), True, "norm"
    if arch == "ghmoe":
        win = 7 if img_size % 7 == 0 else (8 if img_size % 8 == 0 else 4)
        return GHMoEViT(num_classes, img_size=img_size, dim=192, depth=6,
                        n_experts=4, window=win), True, "norm"
    if arch == "ghmoe_conv":                    # ablation: same GH-MoE ViT, convolutional stem
        win = 7 if img_size % 7 == 0 else (8 if img_size % 8 == 0 else 4)
        m = GHMoEViT(num_classes, img_size=img_size, dim=192, depth=6, n_experts=4, window=win)
        m.embed.proj = conv_stem(3, 192)       # replaces the 16x16/16 patchify conv, same B,192,g,g
        return m, True, "norm"
    if arch == "simplecnn":
        return SimpleCNN(num_classes), False, "features.4"
    raise ValueError(arch)
