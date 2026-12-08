"""Selection policy: error-feedback-aware "fair + magnitude" sparse picking.

For every gradient tensor of ``n`` elements and send ratio ``r`` we pick
``k ~= r*n`` coordinates per step:

* **fair half** -- a deterministic rotating contiguous block driven by a
  per-tensor cursor.  The cursor advances by the fair-block width every step
  on every rank (the decision depends only on ``(n, r, cursor)``, never on
  values or rank), so the fair coordinates are the SAME on all ranks and --
  crucially -- every coordinate is revisited with a provable upper bound on
  the gap even if its gradient is tiny and never wins a magnitude contest.
* **importance half** -- the largest ``|v|`` coordinates of the accumulated
  error-feedback buffer ``v = g + residual`` (fair coordinates are excluded).
  This concentrates bandwidth on large accumulated mass, which is what makes
  the compressed training track full synchronization closely.

Special cases:

* ``n == 0`` -> nothing to do.
* ``r*n < 1`` (i.e. ``n < 1/r``: a tensor smaller than the inverse ratio) ->
  send the whole tensor every step.  Such tensors are cheap individually and
  this makes their synchronization exactly the dense mean (residual stays
  zero), which is also the required behaviour for bias-like parameters.

Liveness bound (r = 0.01, the tightest required ratio): for a large tensor the
fair width is ``kf = max(1, ceil(k/2))`` with ``k = clamp(round(r*n), 1, n)``.
The rotating cursor traverses the tensor in ``ceil(n/kf)`` steps; the worst
case over rounding gives a maximum gap below ~260 steps at r=0.01, comfortably
inside the 400-step acceptance limit.  See :func:`fair_gap_bound`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SelectionPlan:
    indices: torch.Tensor   # int64, unique local coordinates to transmit
    cursor: int             # new rotating cursor
    k: int                  # total selected count
    k_fair: int
    full_tensor: bool       # True for the n < 1/r (or r == 1) full-send path


def fair_gap_bound(n: int, ratio: float, fair_fraction: float = 0.5) -> int:
    """Upper bound (in steps) on the gap between two fair visits of any
    coordinate for a tensor of ``n`` elements at ratio ``ratio``."""
    if n <= 0:
        return 0
    if ratio >= 1.0 or ratio * n < 1.0:
        return 1
    k = max(1, min(n, int(math.floor(ratio * n + 0.5))))
    kf = max(1, min(k, int(math.ceil(k * float(fair_fraction)))))
    return (n + kf - 1) // kf


def cyclic_gap_bound(n: int, ratio: float) -> int:
    """Max gap between two visits of any coordinate under the coordinated
    cyclic block policy: blocks of width ``k = clamp(round(r*n),1,n)`` tile
    the tensor in ``ceil(n/k)`` steps per sweep."""
    if n <= 0:
        return 0
    if ratio >= 1.0 or ratio * n < 1.0:
        return 1
    k = max(1, min(n, int(math.floor(ratio * n + 0.5))))
    return (n + k - 1) // k


def plan_selection(
    v: torch.Tensor,
    ratio: float,
    cursor: int,
    fair_fraction: float = 0.5,
) -> SelectionPlan:
    """Pick coordinates from accumulated buffer ``v`` (already ``g + e``).

    ``cursor`` is the per-tensor rotating position from the previous step.
    ``fair_fraction`` of the ``k`` slots go to the deterministic rotating
    fair block (hard liveness guarantee); the rest go to magnitude top-k of
    the accumulated buffer.  The returned indices are unique.
    """
    n = int(v.numel())
    if n == 0:
        empty = torch.empty(0, dtype=torch.int64, device=v.device)
        return SelectionPlan(indices=empty, cursor=0, k=0, k_fair=0, full_tensor=True)

    # Small tensor relative to 1/r: send everything, every step.
    if ratio >= 1.0 or ratio * n < 1.0:
        idx = torch.arange(n, dtype=torch.int64, device=v.device)
        return SelectionPlan(indices=idx, cursor=0, k=n, k_fair=n, full_tensor=True)

    k = int(math.floor(ratio * n + 0.5))  # nearest integer, half-up-ish
    k = max(1, min(n, k))
    # Fair slots: at least 1 whenever k >= 1; default ~half.  Clamp so the
    # rotating stream keeps its coverage bound well inside 400 steps at
    # r = 0.01 even after rounding.
    kf = max(1, min(k, int(math.ceil(k * float(fair_fraction)))))
    ki = k - kf

    # Deterministic rotating fair block (same coordinates on every rank).
    offsets = torch.arange(kf, dtype=torch.int64, device=v.device)
    fair = (offsets + int(cursor)) % n
    new_cursor = int((int(cursor) + kf) % n)

    if ki > 0:
        # Magnitude score of the ACCUMULATED buffer (error feedback makes a
        # persistently small coordinate grow until it matters, and the fair
        # block above guarantees coverage regardless).
        score = v.detach().abs()
        # Exclude fair coordinates from the importance contest.  abs() >= 0,
        # so -1 removes them for every floating dtype.
        score[fair] = -1.0
        imp = torch.topk(score, ki, largest=True, sorted=False).indices
        indices = torch.cat((fair, imp), dim=0)
    else:
        indices = fair

    return SelectionPlan(
        indices=indices,
        cursor=new_cursor,
        k=int(indices.numel()),
        k_fair=int(kf),
        full_tensor=False,
    )
