"""[EXPERIMENTAL] Hybrid NorMuon + AdamW optimizer with exact Algorithm-1 RMS normalization.

Quarantined outside the default Path A pipeline (Path A defaults to fused `torch.optim.AdamW`
which is faster and avoids per-step `.item()` CUDA sync overhead).
Fixes the ~24x update-RMS overscaling bug: rescales the row-normalized update `D` to exact
target RMS `0.2` via `0.2 * sqrt(m * n) / (||D||_F + eps)` per NorMuon Algorithm 1!
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import torch
from torch import nn

_POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.2500, -4.3500, 1.8500),
    (2.6500, -2.9500, 1.2800),
)


def _safe_eps(eps: float, default: float = 1e-8) -> float:
    val = float(eps)
    return max(val, 1e-12) if math.isfinite(val) else default


def _clamped_decay_mult(lr: float, wd: float) -> float:
    if wd <= 0.0 or lr <= 0.0:
        return 1.0
    return 1.0 - min(max(lr * wd, 0.0), 0.99)


def polar_orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    if g.ndim != 2:
        raise ValueError(f"polar_orthogonalize expects 2D tensor, got {g.ndim}D")
    if g.numel() == 0:
        return torch.zeros_like(g)
    safe_eps = _safe_eps(eps, default=1e-7)
    safe_steps = max(0, int(steps))
    use_bf16 = g.is_cuda and torch.cuda.is_bf16_supported()
    x = g.bfloat16() if use_bf16 else (g if g.dtype == torch.float64 else g.float())
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    max_abs = x.abs().max()
    if not torch.isfinite(max_abs):
        return torch.zeros_like(g)
    max_abs_f = float(max_abs.item())
    if max_abs_f == 0.0:
        return torch.zeros_like(g)
    if max_abs_f > 1e15:
        x = x / max_abs
    norm = x.norm()
    if not torch.isfinite(norm) or float(norm.item()) <= safe_eps:
        return torch.zeros_like(g)
    x = x / (norm + safe_eps)
    if x.shape[0] > 1:
        for idx in range(safe_steps):
            a, b, c = _POLAR_EXPRESS_COEFFS[min(idx, len(_POLAR_EXPRESS_COEFFS) - 1)]
            gram = x @ x.T
            poly = b * gram + c * (gram @ gram)
            x = a * x + poly @ x
    if transposed:
        x = x.T
    if not torch.isfinite(x).all():
        return torch.zeros_like(g)
    out: torch.Tensor = x.to(g.dtype)
    return out


class HybridNorMuonAdamW(torch.optim.Optimizer):
    """Experimental NorMuon (exact Algorithm-1 RMS=0.2 normalization) + AdamW."""

    def __init__(
        self,
        muon_params: Iterable[nn.Parameter],
        adam_params: Iterable[nn.Parameter],
        *,
        lr: float = 3e-4,
        muon_lr: float | None = None,
        momentum: float = 0.95,
        normuon_beta2: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        muon_weight_decay: float = 0.1,
        adam_weight_decay: float = 0.01,
        ns_steps: int = 5,
        eps: float = 1e-8,
    ) -> None:
        eff_muon_lr = lr if muon_lr is None else muon_lr
        muon_list = list(muon_params)
        for p in muon_list:
            if p.ndim != 2:
                raise ValueError(f"muon_params must be 2D, got {tuple(p.shape)}")
        adam_list = list(adam_params)
        safe_eps = _safe_eps(eps, default=1e-8)
        param_groups = [
            {
                "params": muon_list,
                "use_muon": True,
                "lr": float(eff_muon_lr),
                "momentum": float(momentum),
                "beta2": float(normuon_beta2),
                "weight_decay": float(muon_weight_decay),
                "ns_steps": int(ns_steps),
                "eps": safe_eps,
            },
            {
                "params": adam_list,
                "use_muon": False,
                "lr": float(lr),
                "betas": (float(betas[0]), float(betas[1])),
                "weight_decay": float(adam_weight_decay),
                "eps": safe_eps,
            },
        ]
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            if not math.isfinite(lr) or lr <= 0.0:
                continue
            wd = max(0.0, float(group.get("weight_decay", 0.0)))
            decay_mult = _clamped_decay_mult(lr, wd)
            eps = _safe_eps(float(group.get("eps", 1e-8)), default=1e-8)
            if group["use_muon"]:
                mom = float(group["momentum"])
                beta2 = float(group["beta2"])
                ns_steps = max(0, int(group["ns_steps"]))
                for p in group["params"]:
                    if p.grad is None or p.numel() == 0 or p.ndim != 2:
                        continue
                    g = p.grad
                    if not torch.isfinite(g).all():
                        continue
                    work_dtype = (
                        torch.float32 if g.dtype in (torch.float16, torch.bfloat16) else g.dtype
                    )
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g, dtype=work_dtype)
                        st["row_v"] = torch.ones((g.shape[0], 1), device=g.device, dtype=work_dtype)
                        st["step"] = 0
                    buf: torch.Tensor = st["buf"]
                    row_v: torch.Tensor = st["row_v"]
                    g_w = g.to(dtype=work_dtype)
                    new_buf = buf.to(dtype=work_dtype).mul(mom).add(g_w)
                    g_nesterov = g_w + mom * new_buf
                    ortho = polar_orthogonalize(g_nesterov, steps=ns_steps, eps=eps)
                    row_sq = ortho.pow(2).mean(dim=-1, keepdim=True)
                    new_row_v = (
                        row_v.to(dtype=work_dtype)
                        .mul(beta2)
                        .add(row_sq, alpha=1.0 - beta2)
                        .clamp_(min=0.0)
                    )
                    normed = ortho / (new_row_v.sqrt() + eps)
                    # Exact NorMuon Algorithm 1 RMS scaling: ensures RMS(scaled_update) == 0.2!
                    frob = normed.norm()
                    target_norm = 0.2 * math.sqrt(float(p.shape[0] * p.shape[1]))
                    scaled_update = normed * (target_norm / (frob + eps))
                    if not torch.isfinite(scaled_update).all():
                        continue
                    buf.copy_(new_buf.to(buf.dtype))
                    row_v.copy_(new_row_v.to(row_v.dtype))
                    st["step"] = int(st["step"]) + 1
                    if wd > 0.0:
                        p.mul_(decay_mult)
                    p.add_(scaled_update.to(p.dtype), alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                for p in group["params"]:
                    if p.grad is None or p.numel() == 0:
                        continue
                    g = p.grad
                    if not torch.isfinite(g).all():
                        continue
                    work_dtype = (
                        torch.float32 if g.dtype in (torch.float16, torch.bfloat16) else g.dtype
                    )
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(g, dtype=work_dtype)
                        st["v"] = torch.zeros_like(g, dtype=work_dtype)
                    t = int(st["step"]) + 1
                    m: torch.Tensor = st["m"]
                    v: torch.Tensor = st["v"]
                    g_w = g.to(dtype=work_dtype)
                    new_m = m.to(dtype=work_dtype).mul(beta1).add(g_w, alpha=1.0 - beta1)
                    new_v = (
                        v.to(dtype=work_dtype)
                        .mul(beta2)
                        .addcmul(g_w, g_w, value=1.0 - beta2)
                        .clamp_(min=0.0)
                    )
                    m_hat = new_m / max(1.0 - float(beta1) ** t, 1e-12)
                    v_hat = new_v / max(1.0 - float(beta2) ** t, 1e-12)
                    update = m_hat / v_hat.sqrt().add(eps)
                    if not torch.isfinite(update).all():
                        continue
                    m.copy_(new_m.to(m.dtype))
                    v.copy_(new_v.to(v.dtype))
                    st["step"] = t
                    if wd > 0.0 and p.ndim >= 2:
                        p.mul_(decay_mult)
                    p.add_(update.to(p.dtype), alpha=-lr)
        return loss


def build_hybrid_optimizer(
    model: nn.Module,
    *,
    muon_lr: float | None = None,
    adam_lr: float = 3e-4,
    weight_decay: float = 0.01,
) -> HybridNorMuonAdamW:
    muon_params: list[nn.Parameter] = []
    adam_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_hidden_2d = (
            param.ndim == 2 and "embed" not in name and "head" not in name and "norm" not in name
        )
        (muon_params if is_hidden_2d else adam_params).append(param)
    return HybridNorMuonAdamW(
        muon_params,
        adam_params,
        lr=adam_lr,
        muon_lr=muon_lr,
        muon_weight_decay=max(weight_decay, 0.05),
        adam_weight_decay=weight_decay,
    )
