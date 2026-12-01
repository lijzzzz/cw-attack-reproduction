"""实验三：κ置信度扫描、CIFAR-10跨数据集、FGSM/DeepFool基线对比。

A. κ ∈ {0, 10, 20, 40, 60} 对 L2 距离与置信度的影响（原论文 Sec. VIII-D）
B. CIFAR-10 上 C&W L2 攻击（跨数据集验证）
C. FGSM / I-FGSM / DeepFool 与 C&W L2 在同一批样本上的对照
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
from src.cw import cw_l2, predict_label
from src.baselines import fgsm_search, deepfool_targeted

ROOT = os.path.dirname(os.path.abspath(__file__))


def load_model(dataset, device):
    m = build_model(dataset, 10).to(device)
    ckpt = torch.load(os.path.join(ROOT, "results", f"{dataset}_baseline.pt"), map_location=device)
    m.load_state_dict(ckpt["model"])
    m.eval()
    return m


def get_batch(model, dataset, n, seed, device):
    _, te = load_dataset(dataset)
    x = torch.stack([te[i][0] for i in range(len(te))]).to(device)
    y = torch.tensor([te[i][1] for i in range(len(x))], device=device)
    pred = predict_label(model, x)
    correct = (pred == y).nonzero().flatten()
    g = torch.Generator().manual_seed(seed)
    sel = correct[torch.randperm(len(correct), generator=g)][:n].tolist()
    return x[sel], y[sel]


def confidence(model, adv, target):
    with torch.no_grad():
        p = torch.softmax(model(adv), dim=1)
    return p.gather(1, target.unsqueeze(1)).squeeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--samples", type=int, default=60)
    ap.add_argument("--max-iter", type=int, default=600)
    ap.add_argument("--bsteps", type=int, default=6)
    args = ap.parse_args()

    set_seed(args.seed)
    t0 = time.time()
    model = load_model("mnist", args.device)
    x, y = get_batch(model, "mnist", args.samples, args.seed, args.device)
    tgt = (y + 1) % 10

    # ---------- A. κ 扫描 ----------
    kappa_rows = []
    for kappa in [0.0, 10.0, 20.0, 40.0, 60.0]:
        t1 = time.time()
        out = cw_l2(model, x, tgt, targeted=True, kappa=kappa, max_iter=args.max_iter,
                    binary_search_steps=args.bsteps, seed=args.seed)
        succ = out["success"]
        conf = confidence(model, out["adv"], tgt)
        l2s = out["l2"][succ]
        kappa_rows.append({"kappa": kappa, "success": int(succ.sum()), "total": len(succ),
                           "success_rate": float(succ.float().mean()),
                           "l2_mean": float(l2s.mean()) if len(l2s) else None,
                           "target_conf_mean": float(conf[succ].mean()) if succ.any() else None,
                           "elapsed_sec": round(time.time() - t1, 1)})
        print(f"[exp3] kappa={kappa:.0f}: succ={int(succ.sum())}/{len(succ)} "
              f"L2={float(l2s.mean()) if len(l2s) else float('nan'):.2f} "
              f"conf={float(conf[succ].mean()) if succ.any() else float('nan'):.3f}", flush=True)
    pd.DataFrame(kappa_rows).to_csv(os.path.join(ROOT, "results", "exp3_kappa.csv"), index=False)

    # ---------- C. 基线对比（MNIST，同批样本）----------
    eps_list = [i / 255.0 for i in range(1, 129)]
    base_rows = []
    t1 = time.time()
    o_fgsm = fgsm_search(model, x, tgt, eps_list, iterative=False)
    base_rows.append({"attack": "FGSM", "success": int(o_fgsm["success"].sum()),
                      "total": len(x), "success_rate": float(o_fgsm["success"].float().mean()),
                      "l2_mean": float(o_fgsm["l2"][o_fgsm["success"]].mean())})
    print(f"[exp3] FGSM: {int(o_fgsm['success'].sum())}/{len(x)}", flush=True)

    o_ifgsm = fgsm_search(model, x, tgt, eps_list, iterative=True, steps=40)
    base_rows.append({"attack": "I-FGSM", "success": int(o_ifgsm["success"].sum()),
                      "total": len(x), "success_rate": float(o_ifgsm["success"].float().mean()),
                      "l2_mean": float(o_ifgsm["l2"][o_ifgsm["success"]].mean())})
    print(f"[exp3] I-FGSM: {int(o_ifgsm['success'].sum())}/{len(x)}", flush=True)

    o_dfs = deepfool_targeted(model, x, tgt, max_iter=30)
    base_rows.append({"attack": "DeepFool", "success": int(o_dfs["success"].sum()),
                      "total": len(x), "success_rate": float(o_dfs["success"].float().mean()),
                      "l2_mean": float(o_dfs["l2"][o_dfs["success"]].mean())})
    print(f"[exp3] DeepFool: {int(o_dfs['success'].sum())}/{len(x)}", flush=True)

    o_cw = cw_l2(model, x, tgt, targeted=True, max_iter=args.max_iter,
                 binary_search_steps=args.bsteps, seed=args.seed)
    base_rows.append({"attack": "C&W L2", "success": int(o_cw["success"].sum()),
                      "total": len(x), "success_rate": float(o_cw["success"].float().mean()),
                      "l2_mean": float(o_cw["l2"][o_cw["success"]].mean())})
    print(f"[exp3] C&W L2: {int(o_cw['success'].sum())}/{len(x)} "
          f"({time.time()-t1:.1f}s)", flush=True)
    pd.DataFrame(base_rows).to_csv(os.path.join(ROOT, "results", "exp3_baselines.csv"), index=False)

    # ---------- B. CIFAR-10 跨数据集 ----------
    if os.path.exists(os.path.join(ROOT, "results", "cifar10_baseline.pt")):
        print("[exp3] running CIFAR-10 C&W L2 ...", flush=True)
        m2 = load_model("cifar10", args.device)
        x2, y2 = get_batch(m2, "cifar10", min(args.samples, 40), args.seed, args.device)
        t2 = (y2 + 1) % 10
        o2 = cw_l2(m2, x2, t2, targeted=True, max_iter=args.max_iter,
                   binary_search_steps=args.bsteps, seed=args.seed)
        succ = o2["success"]
        cifar_summary = {"success": int(succ.sum()), "total": len(succ),
                         "success_rate": float(succ.float().mean()),
                         "l2_mean": float(o2["l2"][succ].mean()) if succ.any() else None,
                         "l2_max": float(o2["l2"][succ].max()) if succ.any() else None}
        save_json(os.path.join(ROOT, "results", "exp3_cifar10_summary.json"), cifar_summary)
        torch.save({"orig": x2.cpu(), "adv": o2["adv"].cpu()},
                   os.path.join(ROOT, "results", "exp3_cifar10_images.pt"))
        print(f"[exp3] CIFAR-10: {cifar_summary}", flush=True)

    save_json(os.path.join(ROOT, "results", "exp3_summary.json"),
              {"kappa_scan": kappa_rows, "baselines": base_rows,
               "elapsed_sec": round(time.time() - t0, 1)})
    print(f"[exp3] DONE elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
