"""Polar approximations and row balancing shared by Comet and Aurora."""

from __future__ import annotations

from collections.abc import Callable

from torch import Tensor

POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def polar_express(x: Tensor, steps: int = 5) -> Tensor:
    """Approximate the polar factor using Polar Express-style matmul iterations."""
    if x.ndim < 2:
        raise ValueError("polar_express expects a matrix or batched matrices")
    wide = x.size(-2) <= x.size(-1)
    y = x
    if not wide:
        y = y.mT
    y = y / (y.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    for a, b, c in POLAR_EXPRESS_COEFFS[:steps]:
        gram = y @ y.mT
        poly = b * gram + c * (gram @ gram)
        y = a * y + poly @ y
    if not wide:
        y = y.mT
    return y


def simple_quintic_polar(x: Tensor, steps: int = 12, eps: float = 1e-7) -> Tensor:
    """Approximate the polar factor with Aurora's simple-quintic iteration."""
    if x.ndim < 2:
        raise ValueError("simple_quintic_polar expects a matrix or batched matrices")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if eps <= 0:
        raise ValueError("eps must be positive")

    transposed = x.size(-2) > x.size(-1)
    y = x.float()
    if transposed:
        y = y.mT
    y = y / (y.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        gram = y @ y.mT
        poly = -1.5 * gram + 0.5 * (gram @ gram)
        y = 2.0 * y + poly @ y
    if transposed:
        y = y.mT
    return y.to(dtype=x.dtype)


def balanced_polar(
    matrix: Tensor,
    polar: Callable[[Tensor], Tensor],
    iterations: int,
    beta: float,
    eps: float = 1e-7,
) -> Tensor:
    """Balance row energy on a tall FP32 matrix using the supplied polar iteration."""
    target = matrix.size(-1) / matrix.size(-2)
    scale = matrix.norm(dim=-1, keepdim=True).clamp_min(eps).reciprocal()
    result = polar(scale * matrix)
    for _ in range(1, iterations):
        row_energy = result.float().square().sum(dim=-1, keepdim=True).clamp_min(eps * eps)
        scale = scale * (target / row_energy).pow(beta)
        result = polar(scale * matrix)
    return result
