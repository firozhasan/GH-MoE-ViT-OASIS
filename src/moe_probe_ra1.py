# -*- coding: utf-8 -*-
"""MoE probes on the saved fold-0 checkpoints (GPU job). Reviewer 2.2 (are the experts complementary?) and
Reviewer 2.6 (an actual sparse routing implementation, timed).
  0 reproduction  Linux re-inference of the fold-0 Hybrid / conv-stem GH-MoE ViT checkpoints (stored in fp16) on the
                  fold-0 test subjects vs the saved predictions of the original runs
  1 interventions the trained routers are replaced at test time; every MoE layer of the model at once:
                  learned Top-2 (reference) | Top-1 | all four experts, equal weights | two random experts per token |
                  router scores permuted across experts | every token to one expert (x4) | one expert removed (x4)
                  -> slice / subject macro F1, binary subject AUC, agreement with the learned predictions, and the
                  relative change of the MoE-layer output
  2 similarity    on the fold-0 test tokens: linear CKA and mean token-wise cosine similarity between the four experts'
                  outputs, per MoE layer; reference: the same statistics for the untrained (initial) experts
  3 sparse        a sparse Top-2 dispatch (tokens gathered per expert, each expert run only on its tokens, results
                  scattered back) is checked against the dense masked computation and timed against it, layer-only and
                  whole model, GPU fp16 autocast and CPU fp32; the parameter-matched dense-FFN variant and the
                  standard-block control are timed alongside
Output: results_ra1/moe_probe.json"""
import os, sys, json, time, copy
import numpy as np
import torch, torch.nn as nn
from torch.amp import autocast
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from backbones import build_arch
from model import MoE
from data_cv import build_cv_loaders, CLASSES
from analyze_subject import f1_macro_fast

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = os.path.join(HERE, "results_cv", "t88m_age60")
OUT = os.path.join(HERE, "results_ra1")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ MoE forward with interventions / sparse dispatch
def moe_forward(self, x):
    B, N, D = x.shape; E = self.n
    logits = self.gate(x); probs = logits.softmax(-1)
    mode = getattr(self, "mode", "learned")
    if mode == "permuted":
        probs = probs[..., self.perm]
    if mode.startswith("drop"):
        k = int(mode[-1]); probs = probs.clone(); probs[..., k] = 0
    if mode.startswith("single"):
        k = int(mode[-1]); w = torch.zeros_like(probs); w[..., k] = 1
    elif mode == "uniform":
        w = torch.full_like(probs, 1.0 / E)
    elif mode == "random2":
        g = torch.Generator(device=x.device).manual_seed(int(self.seed))
        r = torch.rand(probs.shape, generator=g, device=x.device, dtype=torch.float32)
        ti = r.topk(2, -1).indices; w = torch.zeros_like(probs).scatter_(-1, ti, 0.5)
    else:
        kk = 1 if mode == "top1" else self.k
        tv, ti = probs.topk(kk, -1); tv = tv / (tv.sum(-1, keepdim=True) + 1e-9)
        w = torch.zeros_like(probs).scatter_(-1, ti, tv)
    if getattr(self, "sparse", False):
        y = sparse_combine(self.experts, x, w)
    else:
        outs = torch.stack([e(x) for e in self.experts], dim=-2)
        y = (outs * w.unsqueeze(-1)).sum(-2)
        if getattr(self, "capture", None) is not None:
            self.capture.append(outs.detach().float().reshape(-1, E, D).cpu())
    if getattr(self, "record_out", None) is not None:
        self.record_out.append(y.detach().float().cpu())
    return y, y.new_zeros(()), None


def sparse_combine(experts, x, w):
    """true sparse dispatch: each expert runs only on the tokens whose weight for it is non-zero."""
    B, N, D = x.shape; xf = x.reshape(-1, D); wf = w.reshape(-1, w.shape[-1])
    y = torch.zeros_like(xf)
    for e, ex in enumerate(experts):
        idx = wf[:, e].nonzero(as_tuple=True)[0]
        if idx.numel():
            y.index_add_(0, idx, (ex(xf[idx]) * wf[idx, e:e + 1]).to(y.dtype))
    return y.reshape(B, N, D)


MoE.forward = moe_forward


def moes(model):
    return [m for m in model.modules() if isinstance(m, MoE)]


def set_mode(model, mode, seed=0):
    perm = torch.tensor([1, 2, 3, 0])                         # a derangement: no expert keeps its own router score
    for i, m in enumerate(moes(model)):
        m.mode, m.perm, m.seed = mode, perm.to(dev), seed * 100 + i


@torch.no_grad()
def run_test(model, loader, record=False):
    model.eval(); P = []
    for m in moes(model):
        m.record_out = [] if record else None
    for x, _ in loader:
        with autocast("cuda", enabled=dev.type == "cuda"):
            out = model(x.to(dev), return_aux=False)
        P.append(torch.softmax(out.float(), -1).cpu().numpy())
    outs = [torch.cat(m.record_out) if record else None for m in moes(model)]
    for m in moes(model):
        m.record_out = None
    return np.concatenate(P), outs


def scores(y, p, s):
    S = np.unique(s); ys = np.array([y[s == u][0] for u in S]); ps = np.stack([p[s == u].mean(0) for u in S])
    return {"slice_f1": f1_macro_fast(y, p.argmax(1), 3), "subject_f1": f1_macro_fast(ys, ps.argmax(1), 3),
            "subject_auc_binary": float(roc_auc_score(ys > 0, 1 - ps[:, 0])),
            "slice_recall": [float(((p.argmax(1) == c) & (y == c)).sum() / max((y == c).sum(), 1)) for c in range(3)]}


def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic = (X.T @ Y).norm() ** 2
    return float(hsic / ((X.T @ X).norm() * (Y.T @ Y).norm()))


def expert_similarity(model, loader, n_tok=20000):
    caps = []
    for m in moes(model):
        m.capture = []
    set_mode(model, "learned"); run_test(model, loader)
    res = []
    g = torch.Generator().manual_seed(0)
    for m in moes(model):
        O = torch.cat(m.capture); m.capture = None                     # (T, E, D)
        if len(O) > n_tok:
            O = O[torch.randperm(len(O), generator=g)[:n_tok]]
        E = O.shape[1]; O = O.double()
        cka = [[linear_cka(O[:, i], O[:, j]) for j in range(E)] for i in range(E)]
        on = O / O.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cos = [[float((on[:, i] * on[:, j]).sum(-1).mean()) for j in range(E)] for i in range(E)]
        rel = [[float(((O[:, i] - O[:, j]).norm(dim=-1) / O[:, i].norm(dim=-1).clamp_min(1e-12)).mean()) for j in range(E)] for i in range(E)]
        iu = np.triu_indices(E, 1)
        res.append({"cka": cka, "cosine": cos, "relative_l2": rel,
                    "cka_offdiag_mean": float(np.array(cka)[iu].mean()), "cosine_offdiag_mean": float(np.array(cos)[iu].mean()),
                    "relative_l2_offdiag_mean": float(np.array(rel)[iu].mean())})
    return res


# ------------------------------------------------------------------ timing
def timeit(fn, n_warm=10, n_rep=5, n_iter=30, cuda=True):
    for _ in range(n_warm):
        fn()
    if cuda:
        torch.cuda.synchronize()
    t = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        for _ in range(n_iter):
            fn()
        if cuda:
            torch.cuda.synchronize()
        t.append((time.perf_counter() - t0) / n_iter * 1000)
    return {"median_ms": float(np.median(t)), "range_ms": [float(min(t)), float(max(t))]}


@torch.no_grad()
def timing(model_moe, dense_ffn, std_ctrl):
    out = {}
    for devname in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        d = torch.device(devname); cuda = devname == "cuda"
        torch.set_num_threads(8)
        mm = copy.deepcopy(model_moe).to(d).eval(); df = copy.deepcopy(dense_ffn).to(d).eval(); sc = copy.deepcopy(std_ctrl).to(d).eval()
        layer = moes(mm)[0]
        res = {}
        for bs in ((1, 27, 32) if cuda else (1, 27)):
            x = torch.randn(bs, 3, 224, 224, device=d)
            tok = torch.randn(bs, 196, layer.experts[0].w12.in_features, device=d)
            ctx = (lambda: autocast("cuda")) if cuda else (lambda: torch.autocast("cpu", enabled=False))
            r = {}
            for nm, sparse in (("moe_dense_masked", False), ("moe_sparse_dispatch", True)):
                for m in moes(mm):
                    m.sparse = sparse; m.mode = "learned"

                def f_layer():
                    with ctx():
                        layer(tok)

                def f_model():
                    with ctx():
                        mm(x, return_aux=False)
                r[nm] = {"layer": timeit(f_layer, cuda=cuda, n_iter=30 if cuda else 5),
                         "model": timeit(f_model, cuda=cuda, n_iter=20 if cuda else 3, n_rep=5 if cuda else 3)}

            def f_df():
                with ctx():
                    df(x, return_aux=False)

            def f_sc():
                with ctx():
                    sc(x)
            r["hybrid_dense_ffn_model"] = timeit(f_df, cuda=cuda, n_iter=20 if cuda else 3, n_rep=5 if cuda else 3)
            r["standard_block_control_model"] = timeit(f_sc, cuda=cuda, n_iter=20 if cuda else 3, n_rep=5 if cuda else 3)
            res[f"bs{bs}"] = r
        for m in moes(mm):
            m.sparse = False
        out[devname] = res
    return out


def flops_moe_layer(layer, n_tok):
    """multiply-accumulates x 2 per token for the expert FFNs: dense (all E) vs Top-2 sparse; router counted in both."""
    p_exp = sum(p.numel() for p in layer.experts[0].parameters() if p.dim() == 2)
    p_gate = sum(p.numel() for p in layer.gate.parameters() if p.dim() == 2)
    return {"expert_matmul_params": int(p_exp), "router_matmul_params": int(p_gate),
            "gflops_dense_per_image": 2 * n_tok * (layer.n * p_exp + p_gate) / 1e9,
            "gflops_top2_per_image": 2 * n_tok * (layer.k * p_exp + p_gate) / 1e9}


# ------------------------------------------------------------------ main
def main():
    torch.backends.cudnn.benchmark = False
    res = {"device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "torch": torch.__version__}
    MODES = ["learned", "top1", "uniform", "random2", "permuted"] + [f"single{k}" for k in range(4)] + [f"drop{k}" for k in range(4)]
    for arch in ("hybrid", "ghmoe_conv"):
        D = build_cv_loaders("t88m", "age60", 0, batch=32, workers=4)
        model, is_moe, _ = build_arch(arch, 3)
        sd = torch.load(os.path.join(CK, f"{arch}_f0_best.pt"), map_location="cpu")
        model.load_state_dict({k: v.float() for k, v in sd.items()}); model.to(dev).eval()
        z = np.load(os.path.join(CK, f"{arch}_f0_preds.npz")); y, s, p_saved = z["y"], z["subj"], z["p"]
        r = {}
        set_mode(model, "learned"); p0, out0 = run_test(model, D["test"], record=True)
        assert len(p0) == len(y)
        r["reproduction"] = {"max_abs_prob_diff": float(np.abs(p0 - p_saved).max()),
                             "mean_abs_prob_diff": float(np.abs(p0 - p_saved).mean()),
                             "argmax_agreement": float((p0.argmax(1) == p_saved.argmax(1)).mean()),
                             "saved": scores(y, p_saved, s), "linux": scores(y, p0, s)}
        print(arch, "reproduction", r["reproduction"], flush=True)
        r["interventions"] = {}
        for mode in MODES:
            reps = (0, 1, 2) if mode == "random2" else (0,)
            acc = []
            for sd_ in reps:
                set_mode(model, mode, sd_); p, outs = run_test(model, D["test"], record=True)
                rel = [float(((o - o0).norm(dim=-1) / o0.norm(dim=-1).clamp_min(1e-12)).mean()) for o, o0 in zip(outs, out0)]
                acc.append({**scores(y, p, s), "agreement_with_learned": float((p.argmax(1) == p0.argmax(1)).mean()),
                            "moe_output_relative_change": rel})
            r["interventions"][mode] = acc[0] if len(acc) == 1 else {"runs": acc, "slice_f1_mean": float(np.mean([a["slice_f1"] for a in acc]))}
            print(arch, mode, {k: v for k, v in (acc[0]).items() if k in ("slice_f1", "subject_f1", "agreement_with_learned")}, flush=True)
        set_mode(model, "learned")
        # sparse == dense check on the real test set
        for m in moes(model):
            m.sparse = True
        ps_, _ = run_test(model, D["test"])
        for m in moes(model):
            m.sparse = False
        r["sparse_equals_dense"] = {"max_abs_prob_diff": float(np.abs(ps_ - p0).max()),
                                    "argmax_agreement": float((ps_.argmax(1) == p0.argmax(1)).mean())}
        r["expert_similarity_trained"] = expert_similarity(model, D["test"])
        init, _, _ = build_arch(arch, 3); init.to(dev).eval()
        r["expert_similarity_initial"] = expert_similarity(init, D["test"])
        n_tok = 196 if arch == "hybrid" else (224 // 16) ** 2
        r["flops_per_moe_layer"] = flops_moe_layer(moes(model)[0], n_tok)
        r["n_moe_layers"] = len(moes(model))
        res[arch] = r
        if arch == "hybrid":
            hd, _, _ = build_arch("hybrid_dense", 3); sdc, _, _ = build_arch("swin_dense", 3)
            res["timing"] = timing(model.cpu(), hd, sdc); model.to(dev)
        json.dump(res, open(os.path.join(OUT, "moe_probe.json"), "w"), indent=1)
    json.dump(res, open(os.path.join(OUT, "moe_probe.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
