"""评估工具：准确率、logits 目标函数、成功判定。"""
import torch
import torch.nn.functional as F


def accuracy(model, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
    return (pred == y).float().mean().item()


def predict(model, x: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return model(x).argmax(dim=1)


def objective_f6(logits: torch.Tensor, target: torch.Tensor, kappa: float = 0.0,
                 targeted: bool = True) -> torch.Tensor:
    """原论文最有效的目标函数 f6，带置信度 κ。

    定向：max(max_{i≠t} Z_i - Z_t, -κ)，使目标 logit 领先其他类至少 κ。
    非定向：max(Z_s - max_{i≠s} Z_i, -κ)，使原类 logit 落后至少 κ。
    """
    if targeted:
        n = logits.size(1)
        ref_mask = torch.eye(n, dtype=torch.bool, device=logits.device)[target]
        other_max = logits.masked_fill(ref_mask, -1e9).max(dim=1).values
        z_t = logits.gather(1, target.unsqueeze(1)).squeeze(1)
        return torch.clamp(other_max - z_t, min=-kappa)
    else:
        # 非定向：需要传入原始真实类作为 target
        n = logits.size(1)
        ref_mask = torch.eye(n, dtype=torch.bool, device=logits.device)[target]
        other_max = logits.masked_fill(ref_mask, -1e9).max(dim=1).values
        z_s = logits.gather(1, target.unsqueeze(1)).squeeze(1)
        return torch.clamp(z_s - other_max, min=-kappa)


def is_success(model, adv: torch.Tensor, y: torch.Tensor, target: torch.Tensor | None,
               targeted: bool) -> torch.Tensor:
    """用实际预测判定攻击是否成功（与优化目标无关，避免假阳性）。"""
    pred = predict(model, adv)
    if targeted:
        return pred == target
    return pred != y
