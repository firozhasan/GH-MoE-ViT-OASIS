# -*- coding: utf-8 -*-
"""Grad-CAM for any of {vit, swin, maxvit, hybrid, ghmoe}. Hooks a named module,
takes gradient w.r.t. its output, reduces to a per-location weight, reshapes to
the spatial grid, upsamples, overlays."""
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _to_grid(t, grad):
    """t, grad -> cam [B,gh,gw]. Handles [B,N,D] tokens (opt. CLS) and [B,C,H,W]."""
    if t.dim() == 4:                                   # B,C,H,W  (maxvit stage / conv feat)
        if t.size(1) == t.size(2) and t.size(3) != t.size(2):   # B,H,W,C (timm Swin norm is channels-last)
            t, grad = t.permute(0, 3, 1, 2), grad.permute(0, 3, 1, 2)
        w = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((t * w).sum(1))                   # B,H,W
        return cam
    if t.dim() == 3:                                   # B,N,D
        N = t.size(1)
        g = int(round(N ** 0.5))
        if g * g != N and (g + 0) * (g + 0) != N:      # likely a CLS/extra token
            t, grad = t[:, -g * g:], grad[:, -g * g:]  # keep the last g*g tokens
            N = g * g
        w = grad.mean(dim=1, keepdim=True)             # B,1,D
        cam = F.relu((t * w).sum(-1))                  # B,N
        return cam.reshape(cam.size(0), g, g)
    raise RuntimeError(f"unexpected activation shape {tuple(t.shape)}")


@torch.enable_grad()
def gradcam(model, target_name, images, targets, device, is_moe):
    model.eval()
    images = images.to(device)
    store = {}

    mod = dict(model.named_modules()).get(target_name, None)
    if mod is None:                                    # fallbacks
        for cand in ("norm", "head.norm", "blocks.11.norm1", "stages.3"):
            mod = dict(model.named_modules()).get(cand)
            if mod is not None:
                break
    def hook(_, __, out):
        o = out[0] if isinstance(out, (tuple, list)) else out
        store["a"] = o
        o.retain_grad()
    h = mod.register_forward_hook(hook)

    out = model(images, return_aux=False) if is_moe else model(images)
    score = out.gather(1, targets.to(device).view(-1, 1)).sum()
    model.zero_grad(set_to_none=True)
    score.backward()
    a = store["a"]
    cam = _to_grid(a.detach(), a.grad.detach())
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-6)
    cam = F.interpolate(cam.unsqueeze(1), size=images.shape[-2:], mode="bilinear",
                        align_corners=False).squeeze(1)
    h.remove()
    return cam.cpu().numpy(), out.argmax(1).detach().cpu().numpy()


def save_grid(images, cams, y_true, y_pred, classes, path, title, n=12):
    inv = lambda im: (im * 0.5 + 0.5).clip(0, 1).transpose(1, 2, 0)
    n = min(n, len(images)); r = (n + 3) // 4
    fig, ax = plt.subplots(r, 4, figsize=(14, 3.4 * r)); ax = np.atleast_2d(ax).ravel()
    for i in range(n):
        ax[i].imshow(inv(images[i])); ax[i].imshow(cams[i], cmap="jet", alpha=0.45)
        ok = y_true[i] == y_pred[i]
        ax[i].set_title(f"T:{classes[y_true[i]]}\nP:{classes[y_pred[i]]}", fontsize=8,
                        color="green" if ok else "red")
        ax[i].axis("off")
    for j in range(n, len(ax)):
        ax[j].axis("off")
    fig.suptitle(title, fontsize=12); fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=130); plt.close(fig)
