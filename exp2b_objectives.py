"""实验二-B：七个目标函数 f1-f7 消融（独立运行，不重复三范数实验）。

对应论文 Table III：比较不同目标函数在同样 L2 攻击框架下的成功率与距离。
"""
import argparse
import csv
import os
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.utils import set_seed
from src.data import load_dataset
from src.models import build_model
from src.cw import objective_by_name, predict_label

ROOT = os.path.dirname(os.path.abspath(__file__))


def run_one(model, x, ref, obj_name, max_iter=400, bsteps=4, seed=42):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--max-iter", type=int, default=400)
    ap.add_argument("--bsteps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    model = build_model("mnist", 10).to(args.device)
    ckpt = torch.load(os.path.join(ROOT, "results", "mnist_baseline.pt"), map_location=args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    _, te = load_dataset("mnist")
    pred = predict_label(model, torch.stack([te[i][0] for i in range(len(te))]).to(args.device))
    correct = (pred == torch.tensor([te[i][1] for i in range(len(te))], device=args.device)).nonzero().flatten()
    g = torch.Generator().manual_seed(args.seed)
    sel = correct[torch.randperm(len(correct), generator=g)][:args.samples].tolist()
    x = torch.stack([te[i][0] for i in sel]).to(args.device)
    y = torch.tensor([te[i][1] for i in sel], device=args.device)
    tgt = (y + 1) % 10

    t0 = time.time()
    rows = []
    for name in ["f1", "f2", "f3", "f4", "f5", "f6", "f7"]:
        t1 = time.time()
        out = run_one(model, x, tgt, name, max_iter=args.max_iter, bsteps=args.bsteps, seed=args.seed)
        succ = out["success"]
        l2s = out["l2"][succ]
        rows.append({"objective": name, "success": int(succ.sum()), "total": len(succ),
                     "success_rate": round(float(succ.float().mean()), 4),
                     "l2_mean": round(float(l2s.mean()), 4) if len(l2s) else None,
                     "elapsed_sec": round(time.time() - t1, 1)})
        print(f"[exp2b] {name}: {int(succ.sum())}/{len(succ)} "
              f"meanL2={float(l2s.mean()) if len(l2s) else float('nan'):.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "exp2_objectives.csv"), index=False)
    print(f"[exp2b] DONE elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
