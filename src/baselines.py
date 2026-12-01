"""基线攻击：FGSM、Iterative FGSM（I-FGSM）、DeepFool，用于与原论文 Table IV 对照。"""
import torch
import torch.nn.functional as F

from .cw import predict_label


def fgsm_targeted(model, x, target, eps: float, alpha: float = 1.0 / 255,
                  steps: int = 50, iterative: bool = False):
    """FGSM：定向时最大化目标类概率；I-FGSM 用小步长迭代并裁剪到 eps 球。"""
    adv = x.detach().clone()
    if not iterative:
        adv = adv.requires_grad_(True)
        logits = model(adv)
        loss = F.cross_entropy(logits, target)
        grad, = torch.autograd.grad(loss.sum(), adv)
        adv = torch.clamp(adv - alpha * eps * grad.sign(), 0, 1)
    else:
        x0 = x.detach().clone()
        for _ in range(steps):
            adv = adv.detach().requires_grad_(True)
            loss = F.cross_entropy(model(adv), target)
            grad, = torch.autograd.grad(loss.sum(), adv)
            adv = (adv - alpha * grad.sign()).detach()
            adv = torch.clamp(adv, x0 - eps, x0 + eps).clamp(0, 1)
    return adv.detach()


def fgsm_search(model, x, target, eps_list, iterative=False, steps=50):
    """搜索最小成功 eps（原论文做法），返回 (adv, l2, success, eps)。"""
    B = x.size(0)
    best_adv = x.detach().clone()
    best_l2 = torch.full((B,), float("inf"))
    succ = torch.zeros(B, dtype=torch.bool)
    best_eps = torch.zeros(B)
    for eps in eps_list:
        adv = fgsm_targeted(model, x, target, eps, iterative=iterative, steps=steps)
        ok = predict_label(model, adv) == target
        l2 = (adv - x).flatten(1).pow(2).sum(1).sqrt()
        imp = ok & (l2 < best_l2)
        best_adv = torch.where(imp.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1), adv, best_adv)
        best_l2 = torch.where(imp, l2, best_l2)
        succ = succ | ok
        best_eps = torch.where(imp, torch.full_like(best_eps, eps), best_eps)
    return {"adv": best_adv, "l2": best_l2, "success": succ, "eps": best_eps}


def deepfool_targeted(model, x, target, max_iter=50, overshoot=0.02):
    """简化版 DeepFool（定向），用于对照。逐样本循环。"""
    advs = []
    for i in range(x.size(0)):
        xi = x[i:i + 1].detach().clone()
        tgt_i = target[i]                      # 当前样本的目标类（标量）
        adv = xi
        for _ in range(max_iter):
            adv = adv.detach().requires_grad_(True)
            logits = model(adv)
            f = logits[0, tgt_i] - logits.max()
            if f.item() < 0:                   # 目标类已是最大，攻击成功
                break
            g, = torch.autograd.grad(f, adv)
            adv = adv.detach() - (f.abs().item() / (g.abs().sum().item() + 1e-8)) * g.sign()
            adv = adv.clamp(0, 1)
        advs.append(adv.detach())
    adv = torch.cat(advs)
    ok = predict_label(model, adv) == target
    l2 = (adv - x).flatten(1).pow(2).sum(1).sqrt()
    return {"adv": adv, "l2": l2, "success": ok}
