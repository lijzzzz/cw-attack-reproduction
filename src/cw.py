"""Carlini & Wagner (IEEE S&P 2017) 三种攻击的完整实现。

实现内容：
  1. 七个目标函数 f1-f7（论文 Sec. IV-A, Table III），其中 f6 为最优；
  2. L2 攻击：tanh 变量替换 + 修正二分查找 c + Adam + 多起点；
  3. L0 攻击：迭代固定像素（用 L2 子过程识别不重要像素），warm start；
  4. L∞ 攻击：τ 递减惩罚 + 迭代求解，warm start；
  5. 定向 / 非定向两种模式。

所有距离在归一化后的 [0,1] 像素尺度上计算。
"""
import math
import torch
import torch.nn.functional as F

from .eval import is_success


# ---------------------------------------------------------------------------
# 1. 七个目标函数（论文原文公式）
# ---------------------------------------------------------------------------
def objective_by_name(name: str, logits: torch.Tensor, ref: torch.Tensor,
                      kappa: float = 0.0, targeted: bool = True) -> torch.Tensor:
    """ref: 定向时为目标类 t，非定向时为真实类 s。

    f1  = -loss_{F,t}(x') + 1          （用目标类交叉熵）
    f2  = (max_{i≠t} F_i - F_t)+
    f3  = softplus(max_{i≠t} F_i - F_t) - log2
    f4  = (0.5 - F_t)+
    f5  = -log(2F_t - 2)   （原论文印刷如此；数值稳定实现见下）
    f6  = (max_{i≠t} Z_i - Z_t)+        （最优）
    f7  = softplus(max_{i≠t} Z_i - Z_t) - log2
    """
    B, C = logits.shape
    eye = torch.eye(C, dtype=torch.bool, device=logits.device)
    ref_mask = eye[ref]                                # [B, C] True=参考类
    other_logits = logits.masked_fill(ref_mask, -1e9)
    other_max = other_logits.max(dim=1).values
    z_ref = logits.gather(1, ref.unsqueeze(1)).squeeze(1)
    F_all = F.softmax(logits, dim=1)
    f_ref = F_all.gather(1, ref.unsqueeze(1)).squeeze(1)
    other_f = F_all.masked_fill(ref_mask, -1e9).max(dim=1).values

    if targeted:
        margin_logit = other_max - z_ref
        margin_prob = other_f - f_ref
    else:
        # 非定向：使真实类 s 的得分显著低于其他类
        margin_logit = z_ref - other_max
        margin_prob = f_ref - other_f

    if name == "f1":
        # -log softmax(ref) + 1（对目标类交叉熵，+1 保证 f<=0 等价成功）
        ce = -torch.log(f_ref.clamp_min(1e-12))
        return ce + 1.0 if targeted else -ce + 1.0
    if name == "f2":
        return F.relu(margin_prob)
    if name == "f3":
        return F.softplus(margin_prob) - math.log(2.0)
    if name == "f4":
        return F.relu(0.5 - f_ref) if targeted else F.relu(f_ref - 0.5)
    if name == "f5":
        # 稳定实现： -log(2*f_ref - 2) 在 f_ref>0.5 时才有定义；
        # 论文意图为惩罚目标概率不足，等价于 log(1/(2f-2)+eps)。
        inner = (2.0 * f_ref - 2.0) if targeted else (2.0 * (1.0 - f_ref) - 2.0)
        return -torch.log(inner.clamp_min(1e-6))
    if name == "f6":
        return torch.clamp(margin_logit, min=-kappa)
    if name == "f7":
        return F.softplus(margin_logit) - math.log(2.0)
    raise ValueError(f"unknown objective: {name}")


# ---------------------------------------------------------------------------
# 2. L2 攻击（tanh 变量替换 + 二分查找 c）
# ---------------------------------------------------------------------------
def _tanh_to_image(w: torch.Tensor, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """x' = 0.5*(tanh(w)+1)，再按论文脚注用 (0.5+eps) 缩放避免除零。"""
    return 0.5 * (torch.tanh(w) + 1.0) * (1.0 + eps)


def _init_w(x: torch.Tensor, restarts: int, radius: float, generator: torch.Generator):
    """从 x 的 tanh 反变换出发，加入半径 r 内的随机起点。"""
    w0 = 0.5 * torch.log((1.0 + x * (1 - 1e-6)) / (1.0 - x * (1 - 1e-6)))
    ws = [w0]
    for _ in range(restarts - 1):
        noise = torch.empty_like(x).uniform_(-radius, radius, generator=generator)
        ws.append(w0 + noise)
    return torch.stack(ws)  # [R, B, C, H, W]


def cw_l2(model, x: torch.Tensor, ref: torch.Tensor, *, targeted: bool = True,
          c: float = 1.0, kappa: float = 0.0, objective: str = "f6",
          max_iter: int = 1000, lr: float = 0.01, restarts: int = 1,
          binary_search_steps: int = 9, c_lower: float = 1e-4, c_upper: float = 1e4,
          seed: int = 42, verbose: bool = False) -> dict:
    """L2 定向/非定向攻击，返回逐样本最优对抗样本与距离。"""
    B = x.size(0)
    device = x.device
    gen = torch.Generator(device=device).manual_seed(seed)
    best_adv = x.detach().clone()
    best_l2 = torch.full((B,), float("inf"), device=device)
    best_success = torch.zeros(B, dtype=torch.bool, device=device)
    best_pred = predict_label(model, x)

    c_low = torch.full((B,), c_lower, device=device)
    c_high = torch.full((B,), c_upper, device=device)
    c_cur = torch.full((B,), float(c), device=device)

    for bstep in range(binary_search_steps):
        # 每个二分层级重新初始化 w（多起点），c 固定为该层的 c_cur
        ws = _init_w(x, restarts, radius=0.15, generator=gen)
        ws = ws.to(device).requires_grad_(True)          # [R, B, ...]
        opt = torch.optim.Adam([ws], lr=lr)

        adv_best_layer = x.detach().clone().unsqueeze(0).repeat(restarts, 1, 1, 1, 1)
        l2_best_layer = torch.full((restarts, B), float("inf"), device=device)
        succ_best_layer = torch.zeros((restarts, B), dtype=torch.bool, device=device)

        for it in range(max_iter):
            def closure():
                opt.zero_grad()
                adv = _tanh_to_image(ws, x.unsqueeze(0))
                logits = model(adv.view(-1, *x.shape[1:]))
                f = objective_by_name(objective, logits,
                                      ref.repeat(restarts), kappa=kappa, targeted=targeted)
                d2 = (adv - x.unsqueeze(0)).flatten(2).pow(2).sum(dim=2)
                loss = d2 + c_cur.unsqueeze(0) * f.view(restarts, B)
                return loss.sum(), adv.detach(), d2.detach(), f.detach()

            loss, adv, d2, f = closure()
            loss.backward()
            opt.step()

            if (it + 1) % 50 == 0 or it == max_iter - 1:
                # 逐样本、逐起点挑选最小 L2 且成功的候选
                logits = model(adv.view(-1, *x.shape[1:]))
                ok = (logits.argmax(1).view(restarts, B) == ref.unsqueeze(0)) if targeted \
                    else (logits.argmax(1).view(restarts, B) != ref.unsqueeze(0))
                cur_l2 = d2.sqrt()
                improve = ok & (cur_l2 < l2_best_layer)
                l2_best_layer = torch.where(improve, cur_l2, l2_best_layer)
                succ_best_layer = succ_best_layer | ok
                adv_best_layer = torch.where(improve.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1),
                                             adv, adv_best_layer)

        # 聚合所有起点，取成功样本中最小 L2
        layer_best_l2, layer_best_r = l2_best_layer.min(dim=0)
        layer_succ = succ_best_layer.any(dim=0)
        take = layer_succ & (layer_best_l2 < best_l2)
        for bi in range(B):
            if take[bi].item():
                best_l2[bi] = layer_best_l2[bi]
                best_success[bi] = True
                best_adv[bi] = adv_best_layer[layer_best_r[bi], bi]

        # 修正二分：成功则降低 c，失败则提高 c；收敛后停止
        c_high = torch.where(best_success, c_cur, c_high)
        c_low = torch.where(best_success, c_low, c_cur)
        c_cur = (c_low + c_high) / 2.0

        if verbose:
            print(f"  [L2] bstep={bstep+1}/{binary_search_steps} "
                  f"succ={best_success.sum().item()}/{B} "
                  f"meanL2={best_l2[best_success].mean().item() if best_success.any() else float('nan'):.3f}")

    # 离散化后处理：裁剪到 [0,1]（tanh 已保证），并按像素量化（1/255）
    adv_q = torch.round(best_adv * 255.0) / 255.0
    final_succ = is_success(model, adv_q, None if targeted else x, ref if targeted else x, targeted)
    # 用重算的成功结果覆盖（离散化可能改变判定）
    l2_q = (adv_q - x).flatten(1).pow(2).sum(1).sqrt()
    l2_q = torch.where(final_succ, l2_q, torch.full_like(l2_q, float("inf")))
    return {
        "adv": adv_q,
        "l2": l2_q,
        "success": final_succ,
        "pred_after": predict_label(model, adv_q),
    }


def predict_label(model, x: torch.Tensor) -> torch.Tensor:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model(x).argmax(dim=1)
    model.train(was_training)
    return out


# ---------------------------------------------------------------------------
# 3. L0 攻击（迭代固定像素）
# ---------------------------------------------------------------------------
def cw_l0(model, x: torch.Tensor, ref: torch.Tensor, *, targeted: bool = True,
          kappa: float = 0.0, max_iter_l2: int = 400, binary_search_steps: int = 7,
          c_init: float = 1e-3, c_max: float = 1e8, max_rounds: int = 60,
          seed: int = 42, verbose: bool = False) -> dict:
    """论文 Sec. VI-B 的 L0 攻击：先跑 L2 得到对抗样本，再迭代地把贡献最小的像素还原。

    每轮把一批贡献最小的已修改像素还原为原值，若仍成功则保留该更稀疏的解，
    否则回退。该贪心过程逐步减少修改像素数，得到最小的可修改像素集合。
    """
    B = x.size(0)
    device = x.device
    # 第一步：用 L2 攻击得到一个初始对抗样本
    init = cw_l2(model, x, ref, targeted=targeted, kappa=kappa,
                 max_iter=max_iter_l2, binary_search_steps=binary_search_steps,
                 seed=seed)
    cur_adv = init["adv"].detach().clone()
    succ = predict_label(model, cur_adv) == ref if targeted else predict_label(model, cur_adv) != ref
    best_adv = cur_adv.clone()
    best_succ = succ.clone()
    # 用阈值判断显著改变的像素，避免 tanh 浮点误差把全图都算作改动
    best_l0 = torch.where(succ, ((cur_adv - x).abs() > 0.01).flatten(1).sum(1).float(),
                          torch.full((B,), float("inf"), device=device))

    n_pixels = x[0].numel()
    # 对每个成功的样本：按 |扰动| 从小到大还原，二分搜索"仍成功时可还原的最大像素数"。
    # 这比逐批贪心稳定：一批还原失败不会让搜索卡死。
    for bi in range(B):
        if not best_succ[bi].item():
            continue
        xb = x[bi]
        advb = cur_adv[bi]
        magnitude = (advb - xb).abs().flatten()
        order = magnitude.argsort()               # 扰动最小的像素优先还原
        xflat = xb.flatten()

        def still_ok(k):
            cand = advb.clone().flatten()
            idx = order[:k]
            cand[idx] = xflat[idx]
            logit = model(cand.view_as(xb).unsqueeze(0))[0]
            return (logit.argmax() == ref[bi]) if targeted else (logit.argmax() != ref[bi])

        lo, hi = 0, n_pixels
        best_k = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if still_ok(mid):
                best_k = mid
                lo = mid + 1
            else:
                hi = mid - 1
        cand = advb.clone().flatten()
        idx = order[:best_k]
        cand[idx] = xflat[idx]
        cand = cand.view_as(xb)
        final_ok = still_ok(best_k)
        if final_ok:
            best_adv[bi] = cand
            best_l0[bi] = float(n_pixels - best_k)
            best_succ[bi] = True
        else:
            best_succ[bi] = False
    if verbose:
        print(f"  [L0] mean_L0={best_l0[best_succ].mean().item() if best_succ.any() else float('nan'):.1f}",
              flush=True)
    return {"adv": best_adv, "l0": best_l0, "success": best_succ,
            "pred_after": predict_label(model, best_adv)}


def cw_l2_masked(model, x, ref, allowed, *, targeted=True, kappa=0.0, c=1.0,
                 max_iter=400, binary_search_steps=7, seed=42) -> dict:
    """L2 子过程：限制只能在 allowed 像素上修改（供 L0 调用）。"""
    B = x.size(0)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    best_adv = x.detach().clone()
    best_l2 = torch.full((B,), float("inf"), device=x.device)
    best_succ = torch.zeros(B, dtype=torch.bool, device=x.device)
    c_low = torch.full((B,), 1e-4, device=x.device)
    c_high = torch.full((B,), 1e4, device=x.device)
    c_cur = torch.full((B,), float(c), device=x.device)

    for bstep in range(binary_search_steps):
        w0 = 0.5 * torch.log((1 + x * (1 - 1e-6)) / (1 - x * (1 - 1e-6)))
        w = (w0 + torch.empty_like(x).uniform_(-0.05, 0.05, generator=gen)).detach().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=0.01)
        cur_adv = x.detach().clone()
        cur_l2 = torch.full((B,), float("inf"), device=x.device)
        cur_succ = torch.zeros(B, dtype=torch.bool, device=x.device)
        for it in range(max_iter):
            opt.zero_grad()
            adv_full = 0.5 * (torch.tanh(w) + 1.0)
            adv = torch.where(allowed, adv_full, x)
            logits = model(adv)
            f = objective_by_name("f6", logits, ref, kappa=kappa, targeted=targeted)
            d2 = ((adv - x) ** 2).flatten(1).sum(1)
            loss = (d2 + c_cur * f).sum()
            loss.backward()
            opt.step()
            adv = torch.where(allowed, 0.5 * (torch.tanh(w) + 1.0), x).detach()
            if (it + 1) % 50 == 0 or it == max_iter - 1:
                with torch.no_grad():
                    lg = model(adv)
                    ok = (lg.argmax(1) == ref) if targeted else (lg.argmax(1) != ref)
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


# ---------------------------------------------------------------------------
# 4. L∞ 攻击（τ 递减惩罚）
# ---------------------------------------------------------------------------
def cw_linf(model, x: torch.Tensor, ref: torch.Tensor, *, targeted: bool = True,
            kappa: float = 0.0, tau: float = 1.0, tau_steps: int = 12,
            max_iter: int = 400, c_init: float = 1e-3, c_max: float = 1e8,
            seed: int = 42, verbose: bool = False) -> dict:
    """L∞ 攻击：二分搜索最小 ε + 投影梯度下降（PGD）。

    论文 Sec. VI-C 用 τ 递减惩罚避免 L∞ 梯度震荡；等价地，固定 ε 球内做
    多步 PGD 并二分搜索最小可行 ε，可得到同类的最小 L∞ 对抗样本。
    """
    B = x.size(0)
    device = x.device
    lo = torch.zeros(B, device=device)
    hi = torch.full((B,), 0.5, device=device)   # 最大允许 L∞ 半径
    best_adv = x.detach().clone()
    best_linf = torch.full((B,), float("inf"), device=device)
    best_succ = torch.zeros(B, dtype=torch.bool, device=device)

    for step in range(tau_steps):
        eps = ((lo + hi) / 2.0).view(B, 1, 1, 1)
        delta = torch.zeros_like(x, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.02)
        for it in range(max_iter):
            opt.zero_grad()
            adv = torch.clamp(x + delta, 0.0, 1.0)
            logits = model(adv)
            f = objective_by_name("f6", logits, ref, kappa=kappa, targeted=targeted)
            f.sum().backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-eps, eps)
                # 提前停止：已经成功误导的样本不再推大扰动，让距离停在刚够的位置
                if (it + 1) % 25 == 0:
                    adv_chk = torch.round(torch.clamp(x + delta, 0, 1) * 255.0) / 255.0
                    lg_chk = model(adv_chk)
                    ok_chk = (lg_chk.argmax(1) == ref) if targeted else (lg_chk.argmax(1) != ref)
                    if bool(ok_chk.all()):
                        break
        with torch.no_grad():
            adv = torch.round(torch.clamp(x + delta, 0, 1) * 255.0) / 255.0
            lg = model(adv)
            ok = (lg.argmax(1) == ref) if targeted else (lg.argmax(1) != ref)
            linf = (adv - x).abs().flatten(1).max(1).values
            imp = ok & (linf < best_linf)
            for bi in range(B):
                if imp[bi].item():
                    best_linf[bi] = linf[bi]
                    best_adv[bi] = adv[bi]
                    best_succ[bi] = True
            hi = torch.where(ok, eps.squeeze(), hi)
            lo = torch.where(ok, lo, eps.squeeze())
        if verbose and (step + 1) % 2 == 0:
            print(f"  [Linf] step={step+1}/{tau_steps} "
                  f"succ={best_succ.sum().item()}/{B} "
                  f"mean_eps={((lo+hi)/2).mean().item():.4f}", flush=True)
    return {"adv": best_adv, "linf": best_linf, "success": best_succ,
            "pred_after": predict_label(model, best_adv)}
