#!/usr/bin/env python3
"""NaN/Inf 一致性验收。

两个阶段，各起 4 个 gloo 进程：

1. ``error`` 模式：第 4 步由 rank 1 注入 NaN，要求【所有】rank 的
   ``synchronize`` 都抛出 ``NonFiniteGradientError``，且异常中的 step /
   bad_ranks 一致（共识结果），错误信息清晰。
2. ``skip`` 模式：第 10 步 rank 2 注入 NaN、第 30 步 rank 0 注入 Inf；
   要求所有 rank 一致返回 ``skipped=True``、库状态（残差/游标）不被污染，
   随后的守恒对拍误差仍 ≤ 1e-6，且恢复后的干净步跨进程逐位一致。

    python scripts/nan_check.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gradsync import GradientSync, init_gloo, NonFiniteGradientError  # noqa: E402
import mp_utils  # noqa: E402

ERR_STEP = 4
ERR_RANK = 1
SKIP_INJECT = {10: ("nan", 2), 30: ("inf", 0)}
SKIP_STEPS = 80


def fill_small(grads, t, rank, seed0=11):
    gen = torch.Generator().manual_seed(seed0 + rank * 100003 + t * 7919)
    for i, g in enumerate(grads):
        if g.numel() > 0:
            g.normal_(0.0, 0.3, generator=gen)


def worker_error(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    init_gloo(args.rank, args.world, args.port, timeout_seconds=30.0)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    gs = GradientSync(default_ratio=0.01, policy="fair_topk", on_nonfinite="error")
    grads = [torch.zeros(1024), torch.zeros(64)]
    saw = None
    try:
        for t in range(1, 13):
            fill_small(grads, t, args.rank)
            if t == ERR_STEP and args.rank == ERR_RANK:
                grads[0][5] = float("nan")
            gs.synchronize(grads, 0.01)
    except NonFiniteGradientError as e:
        saw = {"step": e.step, "bad_ranks": list(e.bad_ranks), "message": str(e)}
        print(f"NAN_ERROR_CONSENSUS_OK rank={args.rank} step={e.step} bad={list(e.bad_ranks)} "
              f"msg={e}", flush=True)
    except Exception as e:  # noqa: BLE001
        saw = {"unexpected": f"{type(e).__name__}: {e}"}
    result = {"rank": args.rank, "saw": saw,
              "pass": bool(saw and saw.get("step") == ERR_STEP and saw.get("bad_ranks") == [ERR_RANK])}
    mp_utils.write_json(outdir / f"result_rank{args.rank}.json", result)
    try:
        dist.barrier()
    except Exception:
        pass
    dist.destroy_process_group()
    return 0 if result["pass"] else 2


def sha(t):
    import hashlib
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def worker_skip(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    init_gloo(args.rank, args.world, args.port, timeout_seconds=30.0)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    w = args.world
    gs = GradientSync(default_ratio=0.01, policy="fair_topk", on_nonfinite="skip")
    grads = [torch.zeros(4096), torch.zeros(256, 256), torch.empty(0)]
    canon = [0, 1, 2]
    used64 = [torch.zeros_like(grads[p], dtype=torch.float64) for p in canon]
    ref64 = [torch.zeros_like(grads[p], dtype=torch.float64) for p in canon]
    skip_seen = []
    digest_bad = 0
    for t in range(1, SKIP_STEPS + 1):
        fill_small(grads, t, args.rank)
        inj = SKIP_INJECT.get(t)
        if inj is not None and args.rank == inj[1]:
            grads[0][7] = float("nan") if inj[0] == "nan" else float("inf")
        # 独立完整同步基线（NaN 步两边都不计入累计）
        refs = [grads[p].clone() for p in canon if grads[p].numel() > 0]
        ref_finite = True
        for r in refs:
            dist.all_reduce(r, op=dist.ReduceOp.SUM)
            r.div_(w)
            ref_finite = ref_finite and bool(torch.isfinite(r).all())
        res = gs.synchronize(grads, 0.01)
        if res.skipped:
            skip_seen.append({"step": t, "bad_ranks": list(res.nonfinite_ranks)})
            continue
        if not ref_finite:
            raise RuntimeError(f"step {t}: ref non-finite but library did not skip")
        for i, p in enumerate(canon):
            if grads[p].numel() > 0:
                ref64[i].add_(refs[i].double())
                used64[i].add_(res.grads[p].double())
        if t % 20 == 0:
            digs = [sha(res.grads[p]) for p in canon if res.grads[p].numel() > 0]
            gathered = [None] * w
            dist.all_gather_object(gathered, digs)
            if any(g != digs for g in gathered):
                digest_bad += 1

    # 残差必须全部有限（NaN 没有进入 EF 状态）
    resid_finite = all(bool(torch.isfinite(e).all()) for e in gs.residuals())
    # 守恒误差
    diffs, refs_flat = [], []
    for i, p in enumerate(canon):
        e64 = gs.residuals()[i].double().clone()
        if gs.residuals()[i].numel() == 0:
            continue
        dist.all_reduce(e64, op=dist.ReduceOp.SUM)
        diffs.append((used64[i] + e64 / w - ref64[i]).reshape(-1))
        refs_flat.append(ref64[i].reshape(-1))
    rel = torch.cat(diffs).norm().item() / max(torch.cat(refs_flat).norm().item(), 1e-30)

    # 恢复后的干净步跨进程逐位
    post_bad = 0
    for t in range(SKIP_STEPS + 1, SKIP_STEPS + 11):
        fill_small(grads, t, args.rank)
        res = gs.synchronize(grads, 0.01)
        digs = [sha(res.grads[p]) for p in canon if res.grads[p].numel() > 0]
        gathered = [None] * w
        dist.all_gather_object(gathered, digs)
        if any(g != digs for g in gathered):
            post_bad += 1

    expected = [{"step": t, "bad_ranks": [r]} for t, (_, r) in sorted(SKIP_INJECT.items())]
    ok = (
        skip_seen == expected
        and gs.skip_count == len(SKIP_INJECT)
        and resid_finite
        and rel <= 1e-6
        and digest_bad == 0
        and post_bad == 0
    )
    result = {"rank": args.rank, "skip_seen": skip_seen, "expected": expected,
              "skip_count": gs.skip_count, "residual_finite": resid_finite,
              "conservation_rel_err": rel, "digest_mismatches": digest_bad,
              "post_restore_digest_bad": post_bad, "pass": bool(ok)}
    mp_utils.write_json(outdir / f"result_rank{args.rank}.json", result)
    print(f"[rank {args.rank}] nan-skip ok={ok} rel={rel:.3e} skips={skip_seen}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if ok else 2


def run_phase(name, worker_fn, args, timeout):
    outdir = mp_utils.RESULTS_DIR / f"nan_{name}"
    outdir.mkdir(parents=True, exist_ok=True)
    for f in outdir.glob("result_rank*.json"):
        f.unlink()
    port = mp_utils.free_port()
    procs = mp_utils.spawn_workers(
        "nan_check.py", args.world, port,
        extra_args=["--worker-mode", name, "--outdir", str(outdir)],
        log_tag=f"nan_{name}",
    )
    codes = mp_utils.wait_workers(procs, timeout=timeout)
    results = []
    for r in range(args.world):
        p = outdir / f"result_rank{r}.json"
        results.append(mp_utils.read_json(p) if p.exists() else {"rank": r, "pass": False})
    return outdir, codes, results


def orchestrate(args) -> int:
    mp_utils.ensure_dirs()
    all_ok = True

    outdir1, codes1, res1 = run_phase("error", worker_error, args, args.timeout)
    print("\n" + "=" * 80 + "\nNaN/Inf 共识【error 模式】\n" + "=" * 80)
    for r in res1:
        print(f"rank{r['rank']}: pass={r.get('pass')} saw={r.get('saw')}")
    phase1 = all(r.get("pass") for r in res1) and all(c == 0 for c in codes1)
    print(f"error 模式: {'PASS —— 所有进程一致抛出清晰的 NonFiniteGradientError' if phase1 else 'FAIL'}")
    if not phase1:
        print(mp_utils.tail_logs("nan_error", None, 30))
    all_ok = all_ok and phase1

    outdir2, codes2, res2 = run_phase("skip", worker_skip, args, args.timeout)
    print("\n" + "=" * 80 + "\nNaN/Inf 共识【skip 模式 + 守恒】\n" + "=" * 80)
    for r in res2:
        print(f"rank{r['rank']}: pass={r.get('pass')} relErr={r.get('conservation_rel_err')} "
              f"resid_finite={r.get('residual_finite')} skips={r.get('skip_seen')}")
    phase2 = all(r.get("pass") for r in res2) and all(c == 0 for c in codes2)
    print(f"skip 模式: {'PASS —— 全体一致跳过、残差未污染、守恒≤1e-6、恢复后逐位一致' if phase2 else 'FAIL'}")
    if not phase2:
        print(mp_utils.tail_logs("nan_skip", None, 30))
    all_ok = all_ok and phase2

    mp_utils.write_json(mp_utils.RESULTS_DIR / "nan_check" / "summary.json",
                        {"error": res1, "skip": res2})
    print("\n>>> NAN CHECK", "ALL PASS <<<" if all_ok else "FAILED <<<")
    return 0 if all_ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--worker-mode", choices=["error", "skip"], default=None)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()
    if args.worker:
        if args.worker_mode == "error":
            sys.exit(worker_error(args))
        if args.worker_mode == "skip":
            sys.exit(worker_skip(args))
        raise SystemExit("--worker-mode required in worker mode")
    sys.exit(orchestrate(args))


if __name__ == "__main__":
    main()
