"""实验四：对抗训练防御评估 + 多种子稳定性。

A. 训练 FGSM 对抗训练模型，比较 C&W L2 在清洁/对抗训练模型上的成功率与距离
B. 三个随机种子（42/43/44）重跑主实验核心指标，报告均值±标准差
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.utils import set_seed, save_json
from src.data import load_dataset, make_loader
from src.models import build_model
from src.cw import cw_l2, predict_label
from src.eval import accuracy

ROOT = os.path.dirname(os.path.abspath(__file__))


def train_adversarial(seed=42, epochs=6, device="cpu", eps=0.03, steps=7, alpha=0.007):
    set_seed(seed)
    tr, te = load_dataset("mnist")
    x_tr = torch.stack([tr[i][0] for i in range(len(tr))])
    y_tr = torch.tensor([tr[i][1] for i in range(len(tr))])
    x_te = torch.stack([te[i][0] for i in range(len(te))])
    y_te = torch.tensor([te[i][1] for i in range(len(te))])
    loader = make_loader(x_tr, y_tr, batch_size=128, shuffle=True)
    model = build_model("mnist", 10).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            # PGD 对抗训练
            delta = torch.zeros_like(xb).uniform_(-eps, eps).detach()
            for _ in range(steps):
                delta = delta.detach().requires_grad_(True)
                loss = F.cross_entropy(model(xb + delta), yb)
                g, = torch.autograd.grad(loss.sum(), delta)
                delta = (delta + alpha * g.sign()).detach()
                delta = torch.clamp(delta, -eps, eps)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb + delta.detach()), yb)
            loss.backward()
            opt.step()
        acc = accuracy(model, x_te.to(device), y_te.to(device))
        print(f"[defense] epoch {ep+1}/{epochs} clean_acc={acc:.4f}", flush=True)
    path = os.path.join(ROOT, "results", "mnist_advtrained.pt")
    torch.save({"model": model.state_dict(), "eps": eps, "steps": steps, "seed": seed}, path)
    return model, accuracy(model, x_te.to(device), y_te.to(device))


def get_batch(model, n, seed, device):
    _, te = load_dataset("mnist")
    x = torch.stack([te[i][0] for i in range(len(te))]).to(device)
    y = torch.tensor([te[i][1] for i in range(len(x))], device=device)
    pred = predict_label(model, x)
    correct = (pred == y).nonzero().flatten()
    g = torch.Generator().manual_seed(seed)
    sel = correct[torch.randperm(len(correct), generator=g)][:n].tolist()
    return x[sel], y[sel]


def attack_on(model, x, y, args, seed):
    tgt = (y + 1) % 10
    out = cw_l2(model, x, tgt, targeted=True, max_iter=args.max_iter,
                binary_search_steps=args.bsteps, seed=seed)
    succ = out["success"]
    return {"success": int(succ.sum()), "total": len(succ),
            "success_rate": float(succ.float().mean()),
            "l2_mean": float(out["l2"][succ].mean()) if succ.any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--samples", type=int, default=60)
    ap.add_argument("--max-iter", type=int, default=600)
    ap.add_argument("--bsteps", type=int, default=6)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    # ---------- A. 对抗训练防御 ----------
    path = os.path.join(ROOT, "results", "mnist_advtrained.pt")
    if not os.path.exists(path) and not args.skip_train:
        print("[defense] training adversarial model ...", flush=True)
        train_adversarial(42, epochs=6, device=args.device)
    if os.path.exists(path):
        m_clean = build_model("mnist", 10).to(args.device)
        m_clean.load_state_dict(torch.load(os.path.join(ROOT, "results", "mnist_baseline.pt"),
                                           map_location=args.device)["model"])
        m_clean.eval()
        m_adv = build_model("mnist", 10).to(args.device)
        ckpt = torch.load(path, map_location=args.device)
        m_adv.load_state_dict(ckpt["model"])
        m_adv.eval()
        x, y = get_batch(m_clean, args.samples, 42, args.device)
        res_clean = attack_on(m_clean, x, y, args, 42)
        res_adv = attack_on(m_adv, x, y, args, 42)
        def_summary = {"clean_model": res_clean, "adv_trained_model": res_adv,
                       "adv_train_eps": ckpt.get("eps"), "adv_train_steps": ckpt.get("steps")}
        save_json(os.path.join(ROOT, "results", "exp4_defense.json"), def_summary)
        print(f"[defense] clean={res_clean}", flush=True)
        print(f"[defense] adv_trained={res_adv}", flush=True)

    # ---------- B. 多种子稳定性 ----------
    rows = []
    for seed in [42, 43, 44]:
        set_seed(seed)
        m = build_model("mnist", 10).to(args.device)
        m.load_state_dict(torch.load(os.path.join(ROOT, "results", "mnist_baseline.pt"),
                                     map_location=args.device)["model"])
        m.eval()
        x, y = get_batch(m, args.samples, seed, args.device)
        r = attack_on(m, x, y, args, seed)
        r["seed"] = seed
        rows.append(r)
        print(f"[multiseed] seed={seed}: {r}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "exp4_multiseed.csv"), index=False)
    ms = {"per_seed": rows,
          "success_rate_mean": float(df["success_rate"].mean()),
          "success_rate_std": float(df["success_rate"].std()),
          "l2_mean_mean": float(df["l2_mean"].mean()),
          "l2_mean_std": float(df["l2_mean"].std())}
    save_json(os.path.join(ROOT, "results", "exp4_multiseed_summary.json"), ms)
    print(f"[multiseed] summary={ms}", flush=True)
    print(f"[exp4] DONE elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
