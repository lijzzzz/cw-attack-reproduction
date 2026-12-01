"""数据加载：MNIST 与 CIFAR-10，使用 torchvision 官方接口。"""
import os
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(ROOT, "data")


def load_dataset(name: str = "mnist", data_root: str = DATA_ROOT):
    """返回 (train_dataset, test_dataset)，张量为 float32 [0,1]，不加归一化。"""
    os.makedirs(data_root, exist_ok=True)
    if name == "mnist":
        tf = transforms.ToTensor()
        tr = datasets.MNIST(data_root, train=True, download=True, transform=tf)
        te = datasets.MNIST(data_root, train=False, download=True, transform=tf)
    elif name == "cifar10":
        tf = transforms.ToTensor()
        tr = datasets.CIFAR10(data_root, train=True, download=True, transform=tf)
        te = datasets.CIFAR10(data_root, train=False, download=True, transform=tf)
    else:
        raise ValueError(f"unknown dataset: {name}")
    return tr, te


def tensors_from_dataset(ds, limit: int | None = None, device: str = "cpu"):
    """把 dataset 收集为 (x, y) 张量；limit 用于取前 N 个样本。"""
    n = len(ds) if limit is None else min(limit, len(ds))
    xs, ys = [], []
    for i in range(n):
        x, y = ds[i]
        xs.append(x)
        ys.append(y)
    return torch.stack(xs).to(device), torch.tensor(ys, dtype=torch.long, device=device)


def make_loader(x: torch.Tensor, y: torch.Tensor, batch_size: int = 128, shuffle: bool = True):
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)
