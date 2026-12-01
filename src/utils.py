"""通用工具：随机种子、JSON读写、路径、计时。"""
import os
import json
import random
import time

import numpy as np
import torch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path


def save_json(path: str, obj: dict):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0


def batch_clone(t: torch.Tensor) -> torch.Tensor:
    return t.detach().clone()
