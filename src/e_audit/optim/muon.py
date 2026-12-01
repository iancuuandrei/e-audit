"""Hybrid NorMuon (Polar Express + Neuron Row-Norm + Moonlight Scaling) + AdamW optimizer."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

# Minimax Polar Express 5-step polynomial coefficients (Amsel et al., ICLR 2026)
_POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.2500, -4.3500, 1.8500),
    (2.6500, -2.9500, 1.2800),
)


def polar_orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step polar matrix sign orthogonalization (bf16 on Ampere/Ada/Hopper, fp32 on T4/CPU)."""
    assert g.ndim == 2
    use_bf16 = g.is_cuda and torch.cuda.is_bf16_supported()
    x = g.bfloat16() if use_bf16 else g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = x.norm()
    if not torch.isfinite(norm) or float(norm.item()) <= eps:
        return torch.zeros_like(g)
    x = x / (norm + eps)
    for idx in range(steps):
        a, b, c = _POLAR_EXPRESS_COEFFS[min(idx, len(_POLAR_EXPRESS_COEFFS) - 1)]
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.T
    out: torch.Tensor = x.to(g.dtype)
    return out


class HybridNorMuonAdamW(torch.optim.Optimizer):
    """Applies NorMuon (Moonlight RMS-scaled orthogonalization + row-wise 2nd moment) + AdamW."""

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
    ) -> None:
        # Moonlight RMS scaling aligns Muon directly with AdamW LR via 0.2 * sqrt(max(m, n))
        eff_muon_lr = lr if muon_lr is None else muon_lr
        param_groups = [
            {
                "params": list(muon_params),
                "use_muon": True,
                "lr": eff_muon_lr,
                "momentum": momentum,
                "beta2": normuon_beta2,
                "weight_decay": muon_weight_decay,
                "ns_steps": ns_steps,
                "eps": 1e-8,
            },
            {
                "params": list(adam_params),
                "use_muon": False,
                "lr": lr,
                "betas": betas,
                "weight_decay": adam_weight_decay,
                "eps": 1e-8,
            },
        ]
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure: None = None) -> None:  # type: ignore[override]
        for group in self.param_groups:
            if group["use_muon"]:
                lr = float(group["lr"])
                mom = float(group["momentum"])
                beta2 = float(group["beta2"])
                wd = float(group["weight_decay"])
                ns_steps = int(group["ns_steps"])
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if not torch.isfinite(g).all():
                        continue
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                        st["row_v"] = torch.ones((g.shape[0], 1), device=g.device, dtype=g.dtype)
                        st["step"] = 0
                    st["step"] += 1
                    buf: torch.Tensor = st["buf"]
                    row_v: torch.Tensor = st["row_v"]

                    buf.mul_(mom).add_(g)
                    g_nesterov = g + mom * buf
                    ortho = polar_orthogonalize(g_nesterov, steps=ns_steps)

                    # NorMuon neuron-wise (row-wise) second-moment normalization
                    row_sq = ortho.pow(2).mean(dim=-1, keepdim=True)
                    row_v.mul_(beta2).add_(row_sq, alpha=1.0 - beta2)
                    normed = ortho / (row_v.sqrt() + eps)

                    # Moonlight RMS scaling: 0.2 * sqrt(max(m, n)) aligns update RMS to AdamW
                    rms_scale = 0.2 * (max(p.shape[0], p.shape[1]) ** 0.5)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(normed, alpha=-lr * rms_scale)
            else:
                lr = float(group["lr"])
                beta1, beta2 = group["betas"]
                wd = float(group["weight_decay"])
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if not torch.isfinite(g).all():
                        continue
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                    st["step"] += 1
                    t = int(st["step"])
                    m: torch.Tensor = st["m"]
                    v: torch.Tensor = st["v"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    m_hat = m / (1.0 - beta1**t)
                    v_hat = v / (1.0 - beta2**t)
                    if wd > 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)


# Backwards-compatible aliases
HybridMuonAdamW = HybridNorMuonAdamW
newton_schulz5 = polar_orthogonalize


def build_hybrid_optimizer(
    model: nn.Module,
    *,
    muon_lr: float | None = None,
    adam_lr: float = 3e-4,
    weight_decay: float = 0.01,
) -> HybridNorMuonAdamW:
    """Partition parameters into 2D hidden matrices (NorMuon) vs 1D/embed/head/conv (AdamW)."""
    muon_params: list[nn.Parameter] = []
    adam_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_hidden_2d = (
            param.ndim == 2
            and "embed" not in name
            and "head" not in name
            and "norm" not in name
        )
        if is_hidden_2d:
            muon_params.append(param)
        else:
            adam_params.append(param)
    return HybridNorMuonAdamW(
        muon_params,
        adam_params,
        lr=adam_lr,
        muon_lr=muon_lr,
        muon_weight_decay=max(weight_decay, 0.05),
        adam_weight_decay=weight_decay,
    )
