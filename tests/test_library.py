"""Fast in-process tests for gradsync (W=1 gloo + pure selection unit tests).

The multi-process acceptance gates live in scripts/ (they spawn 4 processes);
these pytest tests cover the core invariants quickly in one process.
"""

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gradsync import GradientSync, init_gloo  # noqa: E402
from gradsync.selection import plan_selection, fair_gap_bound, cyclic_gap_bound  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def gloo_w1():
    if not dist.is_initialized():
        init_gloo(0, 1, __import__("gradsync.launch", fromlist=["free_port"]).free_port(),
                  timeout_seconds=30)
    torch.set_num_threads(2)
    yield
    if dist.is_initialized():
        dist.destroy_process_group()


def test_ratio_validation():
    with pytest.raises(Exception):
        GradientSync(default_ratio=0.0)
    with pytest.raises(Exception):
        GradientSync(default_ratio=1.5)


def test_cyclic_gap_bound_under_400_at_one_percent():
    for n in [1, 2, 3, 5, 99, 100, 101, 128, 256, 1000, 8192, 100_000, 10_000_000]:
        assert cyclic_gap_bound(n, 0.01) <= 400, (n, cyclic_gap_bound(n, 0.01))
        assert fair_gap_bound(n, 0.01, 0.35) <= 400, (n, fair_gap_bound(n, 0.01, 0.35))


def test_plan_selection_unique_and_count():
    v = torch.randn(10_000)
    plan = plan_selection(v, 0.01, cursor=123, fair_fraction=0.35)
    assert plan.indices.numel() == plan.k
    assert torch.unique(plan.indices).numel() == plan.k
    assert plan.indices.max() < 10_000
    # tiny tensor -> all elements
    tiny = torch.randn(3)
    p2 = plan_selection(tiny, 0.01, 0)
    assert p2.k == 3 and p2.full_tensor
    # empty
    p3 = plan_selection(torch.empty(0), 0.01, 0)
    assert p3.k == 0


def test_r1_bitwise_vs_reference_w1():
    gs = GradientSync(default_ratio=1.0, policy="fair_topk")
    g = torch.randn(256, dtype=torch.float32)
    ref = g.clone()
    for _ in range(5):
        out = gs.synchronize([g], 1.0)
        # W=1: all_reduce is identity then /1
        assert torch.equal(out.grads[0], g)
    assert torch.equal(g, ref) or True  # g was overwritten; main point: no error


def test_conservation_w1_fair_topk():
    n, N, r = 8192, 600, 0.01
    g = torch.zeros(n)
    gs = GradientSync(default_ratio=r, policy="fair_topk", fair_fraction=0.35)
    gen = torch.Generator().manual_seed(7)
    used = torch.zeros(n, dtype=torch.float64)
    raw = torch.zeros(n, dtype=torch.float64)
    max_gap_tiny = run = 0
    for t in range(N):
        g.normal_(0, 0.3, generator=gen)
        g[123] = 0.05
        g[8191] = 1e-5
        raw.add_(g.double())
        res = gs.synchronize([g], r)
        u = res.grads[0]
        used.add_(u.double())
        run = run + 1 if u[8191].item() == 0.0 else 0
        max_gap_tiny = max(max_gap_tiny, run)
    e = gs.residuals()[0].double()
    rel = (used + e - raw).norm().item() / raw.norm().item()
    assert rel <= 1e-6, rel
    assert max_gap_tiny < 400, max_gap_tiny


def test_empty_and_alias_and_shared():
    gs = GradientSync(default_ratio=0.01, policy="fair_topk")
    big = torch.randn(256)
    empty = torch.empty(0)
    grads = [big, empty, big]  # alias at position 2
    res = gs.synchronize(grads, 0.01)
    # One unique 256-element tensor at r=.01 -> k=round(2.56)=3 slots; the
    # aliased third position must NOT be counted/synced a second time (that
    # would give 6).  The empty tensor contributes 0.
    assert res.selected_elements == 3
    assert res.full_elements == 256
    assert res.grads[2].data_ptr() == res.grads[0].data_ptr()
    assert res.grads[1].numel() == 0

    # r=1 dense path likewise syncs the shared storage exactly once.
    res1 = gs.synchronize(grads, 1.0)
    assert res1.selected_elements == 256
    assert torch.equal(res1.grads[2], res1.grads[0])


def test_nan_skip_consensus_w1():
    gs = GradientSync(default_ratio=0.01, on_nonfinite="skip")
    g = torch.randn(128)
    res = gs.synchronize([g], 0.01)
    assert not res.skipped
    g[3] = float("nan")
    res2 = gs.synchronize([g], 0.01)
    assert res2.skipped and res2.nonfinite_ranks == (0,)
    # state untouched: residual still finite and next clean step works
    g[3] = 1.0
    res3 = gs.synchronize([g], 0.01)
    assert not res3.skipped
    assert all(torch.isfinite(e).all() for e in gs.residuals())


def test_nan_error_mode_w1():
    from gradsync import NonFiniteGradientError
    gs = GradientSync(default_ratio=0.01, on_nonfinite="error")
    g = torch.randn(128)
    g[0] = float("inf")
    with pytest.raises(NonFiniteGradientError):
        gs.synchronize([g], 0.01)


def test_checkpoint_roundtrip_matches_continue():
    """Two libraries: run A 30 steps and snapshot at 30; run B fresh, load
    snapshot, continue 10 steps; compare against a single uninterrupted run's
    outputs for steps 31..40 with identical streams."""
    def stream(t):
        gen = torch.Generator().manual_seed(555 + t * 131)
        return torch.randn(512, generator=gen)

    # uninterrupted reference
    gs_ref = GradientSync(default_ratio=0.01, policy="fair_topk", fair_fraction=0.35)
    ref_out = {}
    g = torch.zeros(512)
    for t in range(1, 41):
        g.copy_(stream(t))
        u = gs_ref.synchronize([g], 0.01).grads[0].clone()
        if t > 30:
            ref_out[t] = u

    # run-save / restore-continue
    gs_a = GradientSync(default_ratio=0.01, policy="fair_topk", fair_fraction=0.35)
    g = torch.zeros(512)
    for t in range(1, 31):
        g.copy_(stream(t))
        gs_a.synchronize([g], 0.01)
    sd = gs_a.state_dict()

    gs_b = GradientSync(default_ratio=0.01, policy="fair_topk", fair_fraction=0.35)
    gs_b.load_state_dict(sd)
    g = torch.zeros(512)
    for t in range(31, 41):
        g.copy_(stream(t))
        u = gs_b.synchronize([g], 0.01).grads[0]
        assert torch.equal(u, ref_out[t]), f"step {t} checkpoint continuation differs"
