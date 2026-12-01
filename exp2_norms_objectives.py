"""实验二：三种范数横向对比 + 七个目标函数消融。

A. 同一批 80 个样本上分别跑 L0/L2/L∞，比较成功率与距离（对应论文 Table IV）
B. 七个目标函数 f1-f7 在 100 个样本上的成功率与 L2 距离（对应论文 Table III）
"""
import argparse
import os
import sys
import time
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.utils import set_seed, save_json
from src.data import load_dataset
from src.models import build_model
from src.cw import cw_l2, cw_l0, cw_linf, predict_label, objective_by_name

ROOT = os.path.dirname(os.path.abspath(__file__))


def get_model(device):
    m = build_model("mnist", 10).to(device)
    ckpt = torch.load(os.path.join(ROOT, "results", "mnist_baseline.pt"), map_location=device)
    m.load_state_dict(ckpt["model"])
    m.eval()
    return m


def get_batch(model, n, seed, device):
    _, te = load_dataset("mnist")
    x = torch.stack([te[i][0] for i in range(len(te))]).to(device)
    y = torch.tensor([te[i][1] for i in range(len(x))], device=device)
    pred = predict_label(model, x)
    correct = (pred == y).nonzero().flatten()
    g = torch.Generator().manual_seed(seed)
    sel = correct[torch.randperm(len(correct), generator=g)][:n].tolist()
    return x[sel], y[sel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--bsteps", type=int, default=4)
    args = ap.parse_args()

    set_seed(args.seed)
    t0 = time.time()
    model = get_model(args.device)
    x, y = get_batch(model, args.samples, args.seed, args.device)
    tgt = torch.stack([(y + 1) % 10]).squeeze(0)

    # ---------- A. 三范数对比 ----------
    rows = []
    print("[exp2] running L2 ...", flush=True)
    o2 = cw_l2(model, x, tgt, targeted=True, max_iter=args.max_iter,
               binary_search_steps=args.bsteps, seed=args.seed)
    for i in range(len(x)):
        rows.append({"idx": i, "norm": "L2", "success": bool(o2["success"][i]),
                     "distance": float(o2["l2"][i]) if o2["success"][i] else None})
    print(f"[exp2] L2: {int(o2['success'].sum())}/{len(x)}", flush=True)

    print("[exp2] running Linf ...", flush=True)
    oi = cw_linf(model, x, tgt, targeted=True, tau_steps=6, max_iter=args.max_iter,
                 c_init=1e-3, seed=args.seed)
    for i in range(len(x)):
        rows.append({"idx": i, "norm": "Linf", "success": bool(oi["success"][i]),
                     "distance": float(oi["linf"][i]) if oi["success"][i] else None})
    print(f"[exp2] Linf: {int(oi['success'].sum())}/{len(x)}", flush=True)

    print("[exp2] running L0 ...", flush=True)
    o0 = cw_l0(model, x, tgt, targeted=True, max_iter_l2=200, binary_search_steps=4,
               max_rounds=20, seed=args.seed)
    for i in range(len(x)):
        rows.append({"idx": i, "norm": "L0", "success": bool(o0["success"][i]),
                     "distance": float(o0["l0"][i]) if o0["success"][i] else None})
    print(f"[exp2] L0: {int(o0['success'].sum())}/{len(x)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "exp2_norms_persample.csv"), index=False)
    norm_summary = {}
    for norm, grp in df.groupby("norm"):
        s = grp[grp["success"]]
        norm_summary[norm] = {"success": int(grp["success"].sum()), "total": len(grp),
                              "success_rate": float(grp["success"].mean()),
                              "distance_mean": float(s["distance"].mean()) if len(s) else None,
                              "distance_std": float(s["distance"].std()) if len(s) else None,
                              "distance_median": float(s["distance"].median()) if len(s) else None}
    save_json(os.path.join(ROOT, "results", "exp2_norms_summary.json"),
              {"norms": norm_summary, "samples": args.samples,
               "elapsed_sec": round(time.time() - t0, 1)})

    # ---------- B. 七个目标函数消融 ----------
    from src.cw import objective_by_name
    obj_rows = []
    for name in ["f1", "f2", "f3", "f4", "f5", "f6", "f7"]:
        t1 = time.time()
        out = _cw_l2_with_objective(model, x, tgt, name, max_iter=args.max_iter,
                                    bsteps=args.bsteps, seed=args.seed)
        succ = out["success"]
        l2s = out["l2"][succ]
        obj_rows.append({"objective": name, "success": int(succ.sum()),
                         "total": len(succ), "success_rate": float(succ.float().mean()),
                         "l2_mean": float(l2s.mean()) if len(l2s) else None,
                         "elapsed_sec": round(time.time() - t1, 1)})
        print(f"[exp2] {name}: {int(succ.sum())}/{len(succ)} "
              f"meanL2={float(l2s.mean()) if len(l2s) else float('nan'):.3f}", flush=True)
    obj_df = pd.DataFrame(obj_rows)
    obj_df.to_csv(os.path.join(ROOT, "results", "exp2_objectives.csv"), index=False)
    print(f"[exp2] DONE elapsed={time.time()-t0:.1f}s", flush=True)


def _cw_l2_with_objective(model, x, ref, obj_name, max_iter=600, bsteps=6, seed=42):
    """用指定目标函数跑 L2 攻击（复用 tanh + 二分框架）。"""
    from src.cw import objective_by_name
    B = x.size(0)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    best_adv = x.detach().clone()
    best_l2 = torch.full((B,), float("inf"), device=x.device)
    best_succ = torch.zeros(B, dtype=torch.bool, device=x.device)
    c_low = torch.full((B,), 1e-4, device=x.device)
    c_high = torch.full((B,), 1e4, device=x.device)
    c_cur = torch.full((B,), 1.0, device=x.device)
    for bstep in range(bsteps):
        w0 = 0.5 * torch.log((1 + x * (1 - 1e-6)) / (1 - x * (1 - 1e-6)))
        w = (w0 + torch.empty_like(x).uniform_(-0.1, 0.1, generator=gen)).detach().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=0.01)
        cur_adv = x.detach().clone()
        cur_l2 = torch.full((B,), float("inf"), device=x.device)
        cur_succ = torch.zeros(B, dtype=torch.bool, device=x.device)
        for it in range(max_iter):
            opt.zero_grad()
            adv = 0.5 * (torch.tanh(w) + 1.0)
            logits = model(adv)
            f = objective_by_name(obj_name, logits, ref, targeted=True)
            d2 = ((adv - x) ** 2).flatten(1).sum(1)
            loss = (d2 + c_cur * f).sum()
            loss.backward()
            opt.step()
            adv = (0.5 * (torch.tanh(w) + 1.0)).detach()
            if (it + 1) % 100 == 0 or it == max_iter - 1:
                with torch.no_grad():
                    ok = predict_label(model, adv) == ref
                    l2 = ((adv - x) ** 2).flatten(1).sum(1).sqrt()
                    imp = ok & (l2 < cur_l2)
                    cur_l2 = torch.where(imp, l2, cur_l2)
                    cur_succ = cur_succ | ok
                    cur_adv = torch.where(imp.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1), adv, cur_adv)
        take = cur_succ & (cur_l2 < best_l2)
        for bi in range(B):
            if take[bi].item():
                best_l2[bi] = cur_l2[bi]
                best_adv[bi] = cur_adv[bi]
                best_succ[bi] = True
        c_high = torch.where(best_succ, c_cur, c_high)
        c_low = torch.where(best_succ, c_low, c_cur)
        c_cur = (c_low + c_high) / 2.0
    return {"adv": best_adv, "l2": best_l2, "success": best_succ}


if __name__ == "__main__":
    main()
