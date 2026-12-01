"""实验一：MNIST 上 C&W L2 定向攻击主实验（批量版）。

A. 10x10 源-目标定向攻击矩阵（每类首个正确分类样本，对应原论文 Fig.3）
B. 批量定向攻击，统计成功率与 L2 距离
优化：批量并行处理样本，日志直接写文件避免管道缓冲。
"""
import argparse
import os
import sys
import time
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.utils import set_seed, load_json, save_json
from src.data import load_dataset
from src.models import build_model
from src.cw import cw_l2, predict_label

ROOT = os.path.dirname(os.path.abspath(__file__))


def log(msg, path):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_model(dataset="mnist", device="cpu"):
    cfg = load_json(os.path.join(ROOT, "results", f"{dataset}_baseline_summary.json"))
    m = build_model(dataset, cfg.get("num_classes", 10)).to(device)
    ckpt = torch.load(os.path.join(ROOT, "results", f"{dataset}_baseline.pt"), map_location=device)
    m.load_state_dict(ckpt["model"])
    m.eval()
    return m, cfg


def collect_test(model, device="cpu"):
    _, te = load_dataset("mnist")
    x = torch.stack([te[i][0] for i in range(len(te))]).to(device)
    y = torch.tensor([te[i][1] for i in range(len(x))], device=device)
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--max-iter", type=int, default=600)
    ap.add_argument("--bsteps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-adv", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    t0 = time.time()
    LOGF = os.path.join(ROOT, "results", "exp1_progress.log")
    open(LOGF, "w").close()
    model, cfg = load_model("mnist", args.device)
    x_all, y_all = collect_test(model, args.device)
    pred = predict_label(model, x_all)
    correct = (pred == y_all).nonzero().flatten()
    log(f"baseline loaded, test_acc={cfg['test_acc']:.4f}, correct={len(correct)}", LOGF)

    # ---------- A. 90 组源-目标矩阵（分批，每批 10 个样本）----------
    pairs = [(s, t) for s in range(10) for t in range(10) if s != t]
    first_idx = {}
    for s in range(10):
        first_idx[s] = next((i for i in correct.tolist() if y_all[i].item() == s), None)

    matrix_rows = []
    done = 0
    for start in range(0, len(pairs), args.batch):
        chunk = pairs[start:start + args.batch]
        xs = torch.stack([x_all[first_idx[s]] for s, t in chunk])
        ts = torch.tensor([t for s, t in chunk], device=args.device)
        out = cw_l2(model, xs, ts, targeted=True, max_iter=args.max_iter,
                    binary_search_steps=args.bsteps, seed=args.seed + start)
        for (s, t), ok, l2, pa in zip(chunk, out["success"].tolist(),
                                      out["l2"].tolist(), out["pred_after"].tolist()):
            matrix_rows.append({"source": s, "target": t, "success": bool(ok),
                                "l2": float(l2) if ok else None, "pred_after": int(pa)})
        done += len(chunk)
        log(f"90pair progress {done}/90 success={sum(r['success'] for r in matrix_rows)}", LOGF)
        pd.DataFrame(matrix_rows).to_csv(os.path.join(ROOT, "results", "exp1_90pair.csv"), index=False)

    mat = pd.DataFrame(matrix_rows)
    log(f"90-pair DONE {int(mat['success'].sum())}/90", LOGF)

    # ---------- B. 批量定向攻击 ----------
    g = torch.Generator().manual_seed(args.seed + 1)
    perm = correct[torch.randperm(len(correct), generator=g)].tolist()
    sel = perm[:args.samples]
    rows = []
    advs = []
    origs = []
    for start in range(0, len(sel), args.batch):
        batch = sel[start:start + args.batch]
        xs = x_all[batch]
        ys = y_all[batch]
        ts = (ys + 1) % 10
        out = cw_l2(model, xs, ts, targeted=True, max_iter=args.max_iter,
                    binary_search_steps=args.bsteps, seed=args.seed + start)
        for k, idx in enumerate(batch):
            rows.append({"idx": idx, "true": int(ys[k].item()), "target": int(ts[k].item()),
                         "pred_before": int(pred[idx].item()),
                         "pred_after": int(out["pred_after"][k].item()),
                         "success": bool(out["success"][k].item()),
                         "l2": float(out["l2"][k].item()) if out["success"][k] else None})
            advs.append(out["adv"][k].cpu())
            origs.append(xs[k].cpu())
        log(f"batch progress {start+len(batch)}/{len(sel)} "
            f"success={sum(r['success'] for r in rows)}", LOGF)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "exp1_l2_persample.csv"), index=False)
    succ = df[df["success"]]
    summary = {
        "num_eval": len(df), "num_success": int(df["success"].sum()),
        "success_rate": float(df["success"].mean()),
        "l2_mean": float(succ["l2"].mean()) if len(succ) else None,
        "l2_std": float(succ["l2"].std()) if len(succ) else None,
        "l2_min": float(succ["l2"].min()) if len(succ) else None,
        "l2_max": float(succ["l2"].max()) if len(succ) else None,
        "matrix_success": int(mat["success"].sum()), "matrix_total": len(mat),
        "config": {"max_iter": args.max_iter, "binary_search_steps": args.bsteps,
                   "batch": args.batch, "seed": args.seed, "samples": args.samples,
                   "kappa": 0.0, "objective": "f6", "norm": "L2"},
        "elapsed_sec": round(time.time() - t0, 1),
        "baseline_accuracy": cfg["test_acc"],
    }
    save_json(os.path.join(ROOT, "results", "exp1_l2_summary.json"), summary)
    if args.save_adv:
        torch.save({"orig": torch.stack(origs), "adv": torch.stack(advs)},
                   os.path.join(ROOT, "results", "exp1_l2_images.pt"))
    log(f"DONE {summary}", LOGF)


if __name__ == "__main__":
    main()
