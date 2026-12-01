"""模型定义：按原论文 Table 1/Table 2 复现的 MNIST 与 CIFAR-10 网络。

forward 返回 logits（C&W 攻击需要未归一化的 logits 构造目标函数），
训练时配合 nn.CrossEntropyLoss（内部 softmax）使用。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTCNN(nn.Module):
    """Carlini & Wagner (2017) Table 1 的 MNIST 四层卷积网络。

    conv 1x28x28 -> 16x24x24 (5x5) -> maxpool -> 16x12x12
    conv 16x12x12 -> 32x8x8 (5x5) -> maxpool -> 32x4x4
    fc 512 -> 512 (ReLU) -> fc 512 -> 10 (logits)
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5, stride=1, padding=0)
        self.conv2 = nn.Conv2d(16, 32, 5, stride=1, padding=0)
        self.fc1 = nn.Linear(32 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward_features(self, x: torch.Tensor) -> dict:
        c1 = F.relu(self.conv1(x))
        p1 = F.max_pool2d(c1, 2, 2)
        c2 = F.relu(self.conv2(p1))
        p2 = F.max_pool2d(c2, 2, 2)
        flat = p2.view(p2.size(0), -1)
        f1 = F.relu(self.fc1(flat))
        logits = self.fc2(f1)
        return {"conv1": c1, "conv2": c2, "fc1": f1, "logits": logits}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)["logits"]


class CIFARCNN(nn.Module):
    """CIFAR-10 卷积网络：对应原论文 Table 2 的 3x32x32 分类网络结构。

    conv 3->64 3x3, conv 64->64 3x3, maxpool
    conv 64->128 3x3, conv 128->128 3x3, maxpool
    fc -> 256 -> 10 (logits)
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward_features(self, x: torch.Tensor) -> dict:
        c1 = F.relu(self.conv1(x))
        c2 = F.relu(self.conv2(c1))
        p1 = self.pool(c2)
        c3 = F.relu(self.conv3(p1))
        c4 = F.relu(self.conv4(c3))
        p2 = self.pool(c4)
        flat = p2.view(p2.size(0), -1)
        f1 = F.relu(self.fc1(flat))
        logits = self.fc2(f1)
        return {"conv4": c4, "fc1": f1, "logits": logits}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)["logits"]


def build_model(dataset: str = "mnist", num_classes: int = 10) -> nn.Module:
    if dataset == "mnist":
        return MNISTCNN(num_classes)
    if dataset == "cifar10":
        return CIFARCNN(num_classes)
    raise ValueError(f"unknown dataset: {dataset}")


def softmax_with_temperature(logits: torch.Tensor, T: float = 1.0) -> torch.Tensor:
    return F.softmax(logits / T, dim=1)
