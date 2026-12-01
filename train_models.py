"""训练清洁基线模型（MNIST + CIFAR-10），保存权重与准确率。"""
import argparse
import os
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.utils import set_seed, save_json, ensure_dir
from src.data import load_dataset, make_loader
from src.models import build_model
from src.eval import accuracy

ROOT = os.path.dirname(os.path.abspath(__file__))


def train_one(dataset: str, epochs: int, seed: int, device: str):
    set_seed(seed)
    tr, te = load_dataset(dataset)
    x_tr = torch.stack([tr[i][0] for i in range(len(tr))])
    y_tr = torch.tensor([tr[i][1] for i in range(len(tr))])
    x_te = torch.stack([te[i][0] for i in range(len(te))])
    y_te = torch.tensor([te[i][1] for i in range(len(te))])
    loader = make_loader(x_tr, y_tr, batch_size=128, shuffle=True)

    model = build_model(dataset).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        acc = accuracy(model, x_te.to(device), y_te.to(device))
        print(f"[{dataset}] epoch {ep+1}/{epochs} test_acc={acc:.4f}", flush=True)

    ckpt = os.path.join(ROOT, "results", f"{dataset}_baseline.pt")
    ensure_dir(os.path.dirname(ckpt))
    torch.save({"model": model.state_dict(), "dataset": dataset, "seed": seed,
                "test_acc": accuracy(model, x_te.to(device), y_te.to(device))}, ckpt)
    save_json(os.path.join(ROOT, "results", f"{dataset}_baseline_summary.json"),
              {"dataset": dataset, "seed": seed, "epochs": epochs,
               "test_acc": accuracy(model, x_te.to(device), y_te.to(device)),
               "train_size": len(tr), "test_size": len(te)})
    print(f"[{dataset}] saved {ckpt}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "cifar10"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    train_one(args.dataset, args.epochs, args.seed, args.device)
