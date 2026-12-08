#!/usr/bin/env python3
"""累计守恒对拍脚本（gradsync 验收用）。

做什么
------
起 ``--world`` 个 gloo 进程（默认 4），每个进程持有同一套参数槽位
（含 2D 张量、小于 1/r 的小张量、0 元素张量、以及共享同一存储的别名参数），
每一步用【现场确定性生成】的梯度流驱动 ``gradSync.GradientSync``：

* 比例 r=1：与独立的完整同步（``all_reduce(SUM)`` + ``/W``）逐位
  (``torch.equal``) 对拍；
* r∈{0.01,0.02,0.05,0.1,0.25,0.5}：
  - 每 100 步用 SHA-256 原始字节摘要 + ``all_gather_object`` 验证所有进程
    拿到的梯度逐位一致；
  - N 步后验证守恒恒等式
        Σ_t u_t + mean_r e_r(T) ≈ Σ_t mean_r g_{r,t}
    的 L2 相对误差 ≤ 1e-6（右侧即完整同步的累计梯度，NaN 步两边一致跳过）；
  - r=0.01 下跟踪一个持续 0.05 的大元素和一个持续 1e-5 的长期小元素，
    统计返回梯度中连续为 0 的最大步数（要求 < 400）；
  - 统计每进程每步发出字节数 / 完整梯度字节数（r=0.01 要求 ≤ 3%）；
* 在固定步骤向【某一个】进程注入 NaN/Inf，验证全体一致 skip、状态不被污染
  （skip 步不进任何累计量，且注入步数在所有进程的记录中一致）。

用法
----
    python scripts/conservation_check.py                 # 4 进程完整矩阵
    python scripts/conservation_check.py --quick         # 快速冒烟（r=.01/.5, 300 步）
    python scripts/conservation_check.py --world 4 --steps 1200

退出码 0 表示全部硬指标通过；否则非 0，并在 results/logs/ 留下各进程日志。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gradsync import GradientSync, init_gloo  # noqa: E402
import mp_utils  # noqa: E402

# 参数槽位结构：(shape,)。最后一个槽是 0 元素张量；位置 5 是位置 0 的别名
# （共享参数），在 build_grads 里追加。
SHAPES: list[tuple[int, ...]] = [(8192,), (512, 512), (128,), (5,), (0,)]
CANON_POS = [0, 1, 2, 3, 4]
TRACK_BIG = 123          # 持续非零（0.05）的元素，位于 slot0
TRACK_TINY = 8191        # 长期很小（1e-5）的持续非零元素，位于 slot0
RATIOS = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5]
R1_STEPS = 60

# 注入 NaN/Inf 的步骤 -> (种类, 注入进程 rank)。任一步只有一个进程注入，
# 用来验证跨进程共识。
NAN_INJECTIONS: dict[int, tuple[str, int]] = {
    137: ("nan", 0),
    311: ("inf", 1),
    650: ("nan", 3),
}

CONS_TOL = 1e-6
LIVENESS_LIMIT = 400          # 不允许连续 400 步没被更新 -> 最大零游程 <= 399
BYTE_LIMIT_R01 = 0.03


# --------------------------------------------------------------------------- streams
def build_grads() -> list[torch.Tensor]:
    grads = [torch.zeros(shape, dtype=torch.float32) for shape in SHAPES]
    grads.append(grads[0])  # 共享/别名参数：同一 Tensor 对象再传一次
    return grads


def fill_stream(grads: list[torch.Tensor], t: int, rank: int) -> None:
    """确定性生成第 t 步、rank 进程的梯度流（各 rank 种子不同 => 数据并行下
    各进程局部梯度不同；被跟踪元素所有 rank 同值同号，便于饥饿判定）。"""
    gen = torch.Generator()
    gen.manual_seed(0x5EED + rank * 1_000_003 + t * 97_133)
    scales = (0.30, 0.50, 0.20, 0.10, 0.0)
    for i, g in enumerate(grads[: len(SHAPES)]):
        if g.numel() == 0:
            continue
        g.normal_(0.0, scales[i], generator=gen)
    g0 = grads[0]
    g0[TRACK_BIG] = 0.05 + 0.001 * math.sin(t / 7.0)
    g0[TRACK_TINY] = 1e-5
    inj = NAN_INJECTIONS.get(t)
    if inj is not None:
        kind, bad_rank = inj
        if rank == bad_rank:
            target = grads[1].reshape(-1)
            target[100] = float("nan") if kind == "nan" else float("inf")


def sha256_bytes(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def all_digests_equal(digests: list[str], rank: int, world: int) -> bool:
    gathered: list[object] = [None] * world
    dist.all_gather_object(gathered, digests)
    mine = json.dumps(digests)
    for q, other in enumerate(gathered):
        if q == rank:
            continue
        if json.dumps(other) != mine:
            return False
    return True


def reference_full_mean(grads: list[torch.Tensor]) -> list[torch.Tensor]:
    """独立的完整同步基线：对每个唯一槽位 clone 后 all_reduce(SUM)/W。"""
    refs = [grads[p].clone() for p in CANON_POS]
    w = dist.get_world_size()
    for r in refs:
        if r.numel() > 0:
            dist.all_reduce(r, op=dist.ReduceOp.SUM)
            r.div_(w)
    return refs


def conservation_error(
    gs: GradientSync,
    used64: list[torch.Tensor],
    ref64: list[torch.Tensor],
) -> tuple[float, float, list[float]]:
    """全局守恒相对误差：||Σu + mean_r e_r - Σ full_mean|| / ||Σ full_mean||。"""
    world = gs.world_size
    diffs: list[torch.Tensor] = []
    refs_flat: list[torch.Tensor] = []
    per_slot: list[float] = []
    residuals = gs.residuals()
    for i in range(len(CANON_POS)):
        e64 = residuals[i].double().clone()
        dist.all_reduce(e64, op=dist.ReduceOp.SUM)
        e_mean = e64 / world
        d = used64[i] + e_mean - ref64[i]
        diffs.append(d.reshape(-1))
        refs_flat.append(ref64[i].reshape(-1))
        denom = ref64[i].norm().item()
        per_slot.append(d.norm().item() / denom if denom > 0 else 0.0)
    diff_all = torch.cat(diffs)
    ref_all = torch.cat(refs_flat)
    rel = diff_all.norm().item() / max(ref_all.norm().item(), 1e-30)
    max_elem = float((diff_all.abs().max().item() / max(ref_all.abs().max().item(), 1e-30)))
    return rel, max_elem, per_slot


# --------------------------------------------------------------------------- scenarios
def run_r1(rank: int, world: int, policy: str = "cyclic") -> dict:
    gs = GradientSync(default_ratio=1.0, on_nonfinite="skip", policy=policy)
    grads = build_grads()
    mismatches = 0
    exact_checks = 0
    digest_bad = 0
    digest_checks = 0
    t0 = time.time()
    for t in range(1, R1_STEPS + 1):
        fill_stream(grads, t, rank)
        refs = reference_full_mean(grads)
        res = gs.synchronize(grads, 1.0)
        if res.skipped:
            raise RuntimeError(f"r=1 scenario unexpectedly skipped at step {t}: {res.nonfinite_ranks}")
        for i, p in enumerate(CANON_POS):
            if grads[p].numel() > 0:
                exact_checks += 1
                if not torch.equal(grads[p], refs[i]):
                    mismatches += 1
        if t % 20 == 0 or t == R1_STEPS:
            digs = [sha256_bytes(grads[p]) for p in CANON_POS if grads[p].numel() > 0]
            digest_checks += 1
            if not all_digests_equal(digs, rank, world):
                digest_bad += 1
    return {
        "steps": R1_STEPS,
        "tensor_exact_checks": exact_checks,
        "bitwise_vs_full_mismatches": mismatches,
        "cross_rank_digest_checks": digest_checks,
        "cross_rank_digest_mismatches": digest_bad,
        "elapsed_s": round(time.time() - t0, 2),
        "pass": mismatches == 0 and digest_bad == 0,
    }


def run_compressed(ratio: float, steps: int, rank: int, world: int, policy: str = "cyclic") -> dict:
    gs = GradientSync(default_ratio=ratio, on_nonfinite="skip", policy=policy)
    grads = build_grads()
    used64 = [torch.zeros_like(grads[p], dtype=torch.float64) for p in CANON_POS]
    ref64 = [torch.zeros_like(grads[p], dtype=torch.float64) for p in CANON_POS]

    z_big = z_tiny = 0
    max_gap_big = max_gap_tiny = 0
    digest_bad = digest_checks = 0
    skip_steps: list[int] = []
    expected_skips = sorted(t for t in NAN_INJECTIONS if t <= steps)
    byte_ratios: list[float] = []
    k_per_step: list[int] = []
    t0 = time.time()

    for t in range(1, steps + 1):
        fill_stream(grads, t, rank)
        refs = reference_full_mean(grads)
        ref_finite = all(bool(torch.isfinite(r).all()) for r in refs)

        res = gs.synchronize(grads, ratio)
        if res.skipped:
            skip_steps.append(t)
            # 共识结果必须与注入表一致（所有 rank 看到同一组坏 rank）
            inj = NAN_INJECTIONS.get(t)
            if inj is not None:
                if res.nonfinite_ranks != (inj[1],):
                    raise RuntimeError(
                        f"step {t}: consensus bad ranks {res.nonfinite_ranks} != injected {(inj[1],)}"
                    )
            continue

        if not ref_finite:
            raise RuntimeError(f"step {t}: reference contains non-finite but library did not skip")

        for i, p in enumerate(CANON_POS):
            if grads[p].numel() > 0:
                ref64[i].add_(refs[i].double())
                used64[i].add_(res.grads[p].double())

        u0 = res.grads[0]
        if u0[TRACK_BIG].item() == 0.0:
            z_big += 1
            max_gap_big = max(max_gap_big, z_big)
        else:
            z_big = 0
        if u0[TRACK_TINY].item() == 0.0:
            z_tiny += 1
            max_gap_tiny = max(max_gap_tiny, z_tiny)
        else:
            z_tiny = 0

        full_bytes = sum(grads[p].numel() * grads[p].element_size() for p in CANON_POS)
        byte_ratios.append(res.bytes_sent / full_bytes)
        k_per_step.append(res.selected_elements)

        if t % 100 == 0 or t == steps:
            digs = [sha256_bytes(res.grads[p]) for p in CANON_POS if res.grads[p].numel() > 0]
            digest_checks += 1
            if not all_digests_equal(digs, rank, world):
                digest_bad += 1

    rel_err, max_elem_rel, per_slot = conservation_error(gs, used64, ref64)
    mean_byte_ratio = sum(byte_ratios) / max(len(byte_ratios), 1)
    max_byte_ratio = max(byte_ratios, default=0.0)
    metrics = {
        "ratio": ratio,
        "steps": steps,
        "conservation_rel_err_l2": rel_err,
        "conservation_max_element_rel": max_elem_rel,
        "conservation_per_slot_rel": [round(x, 3) for x in per_slot],
        "max_zero_gap_persistent_big": max_gap_big,
        "max_zero_gap_persistent_tiny": max_gap_tiny,
        "liveness_limit": LIVENESS_LIMIT,
        "cross_rank_digest_checks": digest_checks,
        "cross_rank_digest_mismatches": digest_bad,
        "skip_steps": skip_steps,
        "expected_skip_steps": expected_skips,
        "skip_consistent": skip_steps == expected_skips,
        "mean_payload_byte_ratio": mean_byte_ratio,
        "max_payload_byte_ratio": max_byte_ratio,
        "byte_limit_r01": BYTE_LIMIT_R01,
        "mean_selected_elements": sum(k_per_step) / max(len(k_per_step), 1),
        "fair_gap_bound_slot0": None,  # filled below
        "elapsed_s": round(time.time() - t0, 2),
    }
    from gradsync.selection import fair_gap_bound, cyclic_gap_bound

    bound_fn = cyclic_gap_bound if gs.policy == "cyclic" else fair_gap_bound
    metrics["fair_gap_bound_slot0"] = bound_fn(SHAPES[0][0], ratio)
    ok = (
        rel_err <= CONS_TOL
        and digest_bad == 0
        and max_gap_big < LIVENESS_LIMIT
        and max_gap_tiny < LIVENESS_LIMIT
        and skip_steps == expected_skips
    )
    if ratio == 0.01:
        ok = ok and max_byte_ratio <= BYTE_LIMIT_R01
    metrics["pass"] = bool(ok)
    return metrics


# --------------------------------------------------------------------------- worker
def worker_main(args: argparse.Namespace) -> int:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    init_gloo(args.rank, args.world, args.port, timeout_seconds=30.0)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ratios = [0.01, 0.5] if args.quick else RATIOS
    steps = args.steps if args.steps is not None else (300 if args.quick else 800)

    result: dict = {"rank": args.rank, "world": args.world, "torch": torch.__version__,
                    "policy": args.policy, "scenarios": {}}
    try:
        result["scenarios"]["r=1"] = run_r1(args.rank, args.world, args.policy)
        for r in ratios:
            key = f"r={r}"
            result["scenarios"][key] = run_compressed(r, steps, args.rank, args.world, args.policy)
        result["ok"] = all(s.get("pass", False) for s in result["scenarios"].values())
    except Exception as exc:  # noqa: BLE001 - report to orchestrator
        import traceback

        result["ok"] = False
        result["fatal"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    finally:
        mp_utils.write_json(outdir / f"result_rank{args.rank}.json", result)
        try:
            dist.barrier()
        except Exception:
            pass
        if dist.is_initialized():
            dist.destroy_process_group()
    print(f"[rank {args.rank}] done ok={result['ok']} -> {outdir / f'result_rank{args.rank}.json'}", flush=True)
    return 0 if result["ok"] else 2


# --------------------------------------------------------------------------- orchestrator
def orchestrate(args: argparse.Namespace) -> int:
    mp_utils.ensure_dirs()
    outdir = mp_utils.RESULTS_DIR / "conservation"
    if args.outdir:
        outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for f in outdir.glob("result_rank*.json"):
        f.unlink()

    port = args.port or mp_utils.free_port()
    extra = ["--outdir", str(outdir), "--policy", args.policy]
    if args.quick:
        extra.append("--quick")
    if args.steps is not None:
        extra += ["--steps", str(args.steps)]
    tag = "conservation_quick" if args.quick else "conservation"
    print(f"[orchestrator] spawning {args.world} workers on port {port} (tag={tag})", flush=True)
    procs = mp_utils.spawn_workers(
        "conservation_check.py",
        args.world,
        port,
        extra_args=extra,
        log_tag=tag,
    )
    codes = mp_utils.wait_workers(procs, timeout=args.timeout)
    print(f"[orchestrator] exit codes: {codes}", flush=True)

    results = []
    for r in range(args.world):
        p = outdir / f"result_rank{r}.json"
        if p.exists():
            results.append(mp_utils.read_json(p))
        else:
            print(mp_utils.tail_logs(tag, r, 60))
            results.append({"rank": r, "ok": False, "fatal": "no result json"})

    # 汇总（所有 rank 的集体量应当一致；以 rank0 为准并交叉核对 ok）
    r0 = results[0]
    summary = {"world": args.world, "quick": args.quick, "steps": args.steps, "ranks": results}
    mp_utils.write_json(outdir / "summary.json", summary)

    print("\n" + "=" * 92)
    print(f"累计守恒对拍结果（world={args.world}, quick={args.quick}）  torch={r0.get('torch')}")
    print("=" * 92)
    all_ok = all(bool(r.get("ok")) and c == 0 for r, c in zip(results, codes))

    s1 = r0.get("scenarios", {}).get("r=1")
    if s1:
        print(f"[r=1 精确同步] steps={s1['steps']} 逐位比对张量数={s1['tensor_exact_checks']} "
              f"不一致={s1['bitwise_vs_full_mismatches']}  跨进程摘要不一致={s1['cross_rank_digest_mismatches']} "
              f"  {'PASS' if s1['pass'] else 'FAIL'}  ({s1['elapsed_s']}s)")

    for key, s in r0.get("scenarios", {}).items():
        if key == "r=1":
            continue
        print(
            f"[{key:>6}] N={s['steps']:<4} 守恒relErr={s['conservation_rel_err_l2']:.3e} "
            f"(限 {CONS_TOL:.0e})  跨进程位一致(不一致摘要={s['cross_rank_digest_mismatches']}/{s['cross_rank_digest_checks']})"
        )
        print(
            f"         饥饿最大零游程: 大元素={s['max_zero_gap_persistent_big']} "
            f"小元素={s['max_zero_gap_persistent_tiny']} (限<{LIVENESS_LIMIT}, 理论上界={s['fair_gap_bound_slot0']})  "
            f"NaN步一致跳过={s['skip_consistent']} {s['skip_steps']}"
        )
        print(
            f"         发送字节比: 均值={s['mean_payload_byte_ratio']:.4f} 峰值={s['max_payload_byte_ratio']:.4f} "
            f"(r=.01 限 {BYTE_LIMIT_R01:.0%})  平均选中元素={s['mean_selected_elements']:.0f}  "
            f"{'PASS' if s['pass'] else 'FAIL'}  ({s['elapsed_s']}s)"
        )

    for r in results:
        if not r.get("ok"):
            print(f"\n[rank {r.get('rank')}] FAILED: {r.get('fatal', 'assertion')}")
            if r.get("traceback"):
                print(r["traceback"][-3000:])
    if not all_ok:
        print("\n>>> 对拍未全部通过，日志见 results/logs/ <<<")
        print(mp_utils.tail_logs(tag, None, 25))
        return 1
    print("\n>>> 全部硬指标通过：r=1 逐位相同；r∈[0.01,0.5] 跨进程逐位一致；"
          "守恒误差 ≤1e-6；无 400 步饥饿；NaN 共识跳过；r=.01 字节比 ≤3% <<<")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="gradsync conservation / bitwise / liveness 对拍")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--policy", choices=["cyclic", "fair_topk"], default="fair_topk")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--timeout", type=float, default=1800.0)
    args = ap.parse_args()
    if args.worker:
        sys.exit(worker_main(args))
    sys.exit(orchestrate(args))


if __name__ == "__main__":
    main()
