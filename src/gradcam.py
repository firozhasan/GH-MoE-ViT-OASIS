# -*- coding: utf-8 -*-
"""Grad-CAM for GH-MoE ViT: hook the normalised patch tokens (model._last_tokens),
weight the token-activation map by mean gradient, reshape to the patch grid,
upsample to the image, overlay."""
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@torch.enable_grad()
def gradcam_batch(model, images, targets, grid, device):
    model.eval()
    images = images.to(device).requires_grad_(False)
    acts = {}

    def fhook(_, __, out):
        acts["t"] = out
        out.retain_grad()

    h = model.norm.register_forward_hook(fhook)
    logits = model(images, return_aux=False)
    score = logits.gather(1, targets.to(device).view(-1, 1)).sum()
    model.zero_grad(set_to_none=True)
    score.backward()
    t = acts["t"]                                   # B,N,D
    grad = t.grad                                   # B,N,D
    w = grad.mean(dim=1, keepdim=True)              # B,1,D  (channel weights)
    cam = F.relu((t * w).sum(-1))                   # B,N
    cam = cam.reshape(cam.size(0), grid, grid)
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-6)
    cam = F.interpolate(cam.unsqueeze(1), size=images.shape[-2:], mode="bilinear",
                        align_corners=False).squeeze(1)
    h.remove()
    return cam.detach().cpu().numpy(), logits.argmax(1).detach().cpu().numpy()


def save_grid(images, cams, y_true, y_pred, classes, path, n=12):
    inv = lambda im: (im * 0.5 + 0.5).clip(0, 1).transpose(1, 2, 0)
    n = min(n, len(images))
    r = (n + 3) // 4
    fig, ax = plt.subplots(r, 4, figsize=(14, 3.4 * r))
    ax = np.atleast_2d(ax).ravel()
    for i in range(n):
        img = inv(images[i])
        ax[i].imshow(img)
        ax[i].imshow(cams[i], cmap="jet", alpha=0.45)
        ok = y_true[i] == y_pred[i]
        ax[i].set_title(f"T:{classes[y_true[i]]}\nP:{classes[y_pred[i]]}",
                        fontsize=8, color="green" if ok else "red")
        ax[i].axis("off")
    for j in range(n, len(ax)):
        ax[j].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
