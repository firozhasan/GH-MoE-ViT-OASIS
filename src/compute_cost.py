# -*- coding: utf-8 -*-
"""Computational cost of every model (reviewer minor comment): parameters, forward FLOPs per 224x224 image
(torch.utils.flop_counter, counts matmul/conv FLOPs = 2 x MACs), and GPU inference latency / throughput
(fp16 autocast, batch 1 and batch 32, median over 50 timed passes after 10 warm-up passes).
Note that the MoE layer is implemented densely (every expert is evaluated, then masked; src/model.py), so its
measured FLOPs and latency are those of the dense implementation; the FLOPs a sparse Top-2 dispatch would need
are reported separately ("flops_top2_G").
Output: results_cv/compute_cost.json"""
import os, sys, json, time
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from torch.amp import autocast

sys.path.insert(0, os.path.dirname(__file__))
from backbones import build_arch
from model import MoE

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHS = ["hybrid", "vit", "swin", "maxvit", "resnet", "efficientnet", "densenet", "simplecnn", "ghmoe", "ghmoe_conv",
         "swin_dense", "hybrid_nogate", "hybrid_dense", "hybrid_nofusion", "hybrid_nomonitor", "vit_tiny_conv"]


def flops(model, is_moe, x):
    with FlopCounterMode(display=False) as fc:
        model(x, return_aux=False) if is_moe else model(x)
    return fc.get_total_flops()


def expert_flops(model, x, is_moe):
    """FLOPs spent inside the MoE experts (dense implementation) -> lets us report the Top-2 sparse equivalent."""
    tot = 0
    for m in model.modules():
        if isinstance(m, MoE):
            n_tok = None
            def hook(mod, inp, out, store={}):
                store["n"] = inp[0].shape[0] * inp[0].shape[1]; store["d"] = inp[0].shape[2]
                hook.store = store
            h = m.register_forward_hook(hook)
            with torch.no_grad():
                model(x, return_aux=False) if is_moe else model(x)
            h.remove()
            n, d = hook.store["n"], hook.store["d"]
            hid = m.experts[0].wo.in_features
            per_expert = 2 * n * (d * 2 * hid + hid * d)           # w12 and wo matmuls
            tot += m.n * per_expert
            m._dense_expert_flops = m.n * per_expert; m._top2_expert_flops = m.k * per_expert
    return tot


@torch.no_grad()
def latency(model, is_moe, bs, dev, reps=50):
    x = torch.randn(bs, 3, 224, 224, device=dev)
    f = (lambda: model(x, return_aux=False)) if is_moe else (lambda: model(x))
    with autocast("cuda", enabled=dev.type == "cuda"):
        for _ in range(10):
            f()
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize(); t0 = time.perf_counter(); f(); torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1000)


def main():
    dev = torch.device("cuda")
    out = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "models": {}}
    for a in ARCHS:
        model, is_moe, _ = build_arch(a, 3); model.eval()
        x = torch.randn(1, 3, 224, 224)
        F = flops(model, is_moe, x); ef = expert_flops(model, x, is_moe)
        top2 = sum(getattr(m, "_top2_expert_flops", 0) for m in model.modules())
        model.to(dev)
        r = {"params_M": sum(p.numel() for p in model.parameters()) / 1e6, "flops_G": F / 1e9,
             "flops_top2_G": (F - ef + top2) / 1e9, "latency_bs1_ms": latency(model, is_moe, 1, dev),
             "latency_bs32_ms": latency(model, is_moe, 32, dev)}
        r["throughput_img_s"] = 32 / (r["latency_bs32_ms"] / 1000)
        out["models"][a] = r; print(a, r, flush=True)
        del model; torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(HERE, "results_cv", "compute_cost.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
