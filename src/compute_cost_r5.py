# -*- coding: utf-8 -*-
"""Round-5 cost measurement (M11). Run only when the GPU is otherwise idle.
  * parameters; forward FLOPs per 224 x 224 image with torch.utils.flop_counter (matmul / convolution /
    attention kernels, 2 x MACs); the operator types it counted are listed, and element-wise operations (softmax,
    activations, normalisation, additions, pooling) are NOT counted
  * dense measured FLOPs vs. the FLOPs a hypothetical sparse Top-2 dispatch would need (not measured as latency)
  * latency with fp16 autocast: 20 warm-up passes, then 5 repeats x 50 CUDA-synchronised timed passes; median
    and the range of the 5 repeat medians; batch 1, batch 32, and one subject (27 slices + probability averaging)
  * peak allocated GPU memory for batch 1 and for one subject
Output: results_r5/compute_cost.json"""
import os, sys, json, time, platform
import numpy as np
import torch
import timm
from torch.utils.flop_counter import FlopCounterMode
from torch.amp import autocast

sys.path.insert(0, os.path.dirname(__file__))
from backbones import build_arch
from compute_cost import ARCHS, expert_flops

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def flops(model, is_moe, x):
    with FlopCounterMode(display=False) as fc:
        model(x, return_aux=False) if is_moe else model(x)
    ops = sorted({str(k) for mod in fc.get_flop_counts().values() for k in mod})
    return fc.get_total_flops(), ops


@torch.no_grad()
def timed(f, reps=50, repeats=5, warm=20):
    for _ in range(warm):
        f()
    meds = []
    for _ in range(repeats):
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize(); t0 = time.perf_counter(); f(); torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        meds.append(float(np.median(ts) * 1000))
    return {"median_ms": float(np.median(meds)), "repeat_range_ms": [min(meds), max(meds)]}


def main():
    dev = torch.device("cuda")
    out = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "timm": timm.__version__,
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "python": platform.python_version(),
           "precision": "fp16 autocast", "timing": "20 warm-up, 5 x 50 synchronised passes", "models": {}}
    for a in ARCHS:
        model, is_moe, _ = build_arch(a, 3); model.eval()
        x1 = torch.randn(1, 3, 224, 224)
        F, ops = flops(model, is_moe, x1); ef = expert_flops(model, x1, is_moe)
        top2 = sum(getattr(m, "_top2_expert_flops", 0) for m in model.modules())
        model.to(dev)
        fwd = (lambda x: model(x, return_aux=False)) if is_moe else (lambda x: model(x))
        r = {"params_M": sum(p.numel() for p in model.parameters()) / 1e6, "flops_G": F / 1e9,
             "flops_top2_hypothetical_G": (F - ef + top2) / 1e9, "flop_counted_ops": ops}
        for name, bs in (("bs1", 1), ("bs32", 32), ("subject27", 27)):
            x = torch.randn(bs, 3, 224, 224, device=dev)
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
            with autocast("cuda"):
                if name == "subject27":
                    t = timed(lambda: torch.softmax(fwd(x).float(), 1).mean(0))
                else:
                    t = timed(lambda: fwd(x))
            r[f"latency_{name}"] = t; r[f"peak_mem_{name}_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20
        r["throughput_img_s"] = 32 / (r["latency_bs32"]["median_ms"] / 1000)
        out["models"][a] = r
        print(a, {k: v for k, v in r.items() if k != "flop_counted_ops"}, flush=True)
        del model; torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(HERE, "results_r5", "compute_cost.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
