#!/usr/bin/env python3
"""边界情况验收：0 元素张量、元素数 < 1/r 的小张量、单元素张量、
共享/别名参数（同一 Tensor 在列表中出现两次）、fp64、r=1 精确路径，
以及 cyclic / fair_topk 两种策略下的跨进程【逐位】一致（用 all_gather
回传真实张量后 torch.equal，而不只是摘要）。

    python scripts/edge_cases.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gradsync import GradientSync, init_gloo  # noqa: E402
import mp_utils  # noqa: E402


def exact_cross_rank_equal(t: torch.Tensor, rank: int, world: int) -> bool:
    """Gather the actual tensor from every rank and compare bitwise."""
    if t.numel() == 0:
        return True
    gathered = [torch.empty_like(t) for _ in range(world)]
    dist.all_gather(gathered, t.contiguous())
    return all(torch.equal(g, t) for g in gathered)


def make_list(kind: str) -> list[torch.Tensor]:
    if kind == "mixed":
        big = torch.zeros(256, dtype=torch.float32)     # n=256, r=.01 -> k=3 压缩生效
        tiny = torch.zeros(3, dtype=torch.float32)      # n < 1/r=100 -> 全发
        one = torch.zeros(1, dtype=torch.float32)        # 单元素
        empty = torch.empty(0, dtype=torch.float32)     # 0 元素
        return [big, tiny, one, empty, big]              # 末尾 big 是位置 0 的别名
    if kind == "alias_only":
        shared = torch.zeros(8, 8, dtype=torch.float32)  # 共享参数传两次
        return [shared, shared]
    if kind == "fp64":
        return [torch.zeros(128, dtype=torch.float64), torch.zeros(4, dtype=torch.float64)]
    raise ValueError(kind)


def fill(grads: list[torch.Tensor], t: int, rank: int, seed0: int = 7) -> None:
    gen = torch.Generator().manual_seed(seed0 + rank * 100003 + t * 7919)
    seen: set[int] = set()
    for g in grads:
        key = g.data_ptr()
        if key in seen:
            continue  # 别名只填一次
        seen.add(key)
        if g.numel() > 0:
            g.normal_(0.0, 1.0, generator=gen)


def run_policy(policy: str, rank: int, world: int) -> dict:
    out: dict = {"policy": policy, "cases": {}}

    # ---- r=1 精确路径（与独立 gloo 完整同步逐位相同），mixed 结构 ----
    grads = make_list("mixed")
    gs = GradientSync(default_ratio=1.0, policy=policy, on_nonfinite="error")
    r1_mismatch = 0
    r1_checks = 0
    for t in range(1, 9):
        fill(grads, t, rank)
        refs = [grads[0].clone(), grads[1].clone(), grads[2].clone(), grads[3].clone()]
        for r in refs:
            if r.numel() > 0:
                dist.all_reduce(r, op=dist.ReduceOp.SUM)
                r.div_(world)
        res = gs.synchronize(grads, 1.0)
        canon = [grads[0], grads[1], grads[2], grads[3]]
        for g, ref in zip(canon, refs):
            if g.numel() > 0:
                r1_checks += 1
                if not torch.equal(g, ref):
                    r1_mismatch += 1
    out["cases"]["r1_mixed_bitwise"] = {"checks": r1_checks, "mismatches": r1_mismatch,
                                         "pass": r1_mismatch == 0}

    # ---- 压缩路径：mixed，r=.01 与 r=.5，跨进程逐位 + 别名一致性 ----
    for ratio in (0.01, 0.5):
        grads = make_list("mixed")
        gs = GradientSync(default_ratio=ratio, policy=policy, on_nonfinite="error",
                          fair_fraction=0.35)
        bit_bad = 0
        alias_bad = 0
        steps = 12
        for t in range(1, steps + 1):
            fill(grads, t, rank)
            res = gs.synchronize(grads, ratio)
            # 别名位置必须与规范位置是同一对象且内容逐位一致
            if grads[4].data_ptr() != grads[0].data_ptr() or not torch.equal(grads[4], grads[0]):
                alias_bad += 1
            for p in (0, 1, 2, 3):
                if not exact_cross_rank_equal(res.grads[p], rank, world):
                    bit_bad += 1
        out["cases"][f"compressed_mixed_r{ratio}"] = {
            "cross_rank_bitwise_bad_checks": bit_bad,
            "alias_mismatches": alias_bad,
            "pass": bit_bad == 0 and alias_bad == 0,
        }

    # ---- 仅别名：同一共享参数传两次，同步一次且结果跨进程逐位 ----
    grads = make_list("alias_only")
    gs = GradientSync(default_ratio=0.01, policy=policy, on_nonfinite="error")
    bad = 0
    for t in range(1, 9):
        fill(grads, t, rank)
        res = gs.synchronize(grads, 0.01)
        if res.selected_elements > grads[0].numel():
            bad += 1  # 别名被重复计入选择/通信
        if not exact_cross_rank_equal(res.grads[0], rank, world):
            bad += 1
    out["cases"]["alias_only_single_shared"] = {"bad": bad, "pass": bad == 0}

    # ---- fp64 ----
    grads = make_list("fp64")
    gs = GradientSync(default_ratio=0.25, policy=policy, on_nonfinite="error")
    bad = 0
    for t in range(1, 9):
        fill(grads, t, rank)
        res = gs.synchronize(grads, 0.25)
        for p in (0, 1):
            if res.grads[p].dtype != torch.float64 or not exact_cross_rank_equal(res.grads[p], rank, world):
                bad += 1
    out["cases"]["fp64_r0.25"] = {"bad": bad, "pass": bad == 0}

    out["pass"] = all(c.get("pass", False) for c in out["cases"].values())
    return out


def worker_main(args: argparse.Namespace) -> int:
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "2")))
    init_gloo(args.rank, args.world, args.port, timeout_seconds=30.0)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    result = {"rank": args.rank, "world": args.world, "policies": {}}
    try:
        for policy in ("fair_topk", "cyclic"):
            result["policies"][policy] = run_policy(policy, args.rank, args.world)
        result["ok"] = all(p["pass"] for p in result["policies"].values())
    except Exception as exc:  # noqa: BLE001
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
    print(f"[rank {args.rank}] edge cases ok={result['ok']}", flush=True)
    return 0 if result["ok"] else 2


def orchestrate(args: argparse.Namespace) -> int:
    mp_utils.ensure_dirs()
    outdir = mp_utils.RESULTS_DIR / "edge_cases"
    outdir.mkdir(parents=True, exist_ok=True)
    for f in outdir.glob("result_rank*.json"):
        f.unlink()
    port = args.port or mp_utils.free_port()
    procs = mp_utils.spawn_workers("edge_cases.py", args.world, port,
                                   extra_args=["--outdir", str(outdir)], log_tag="edge")
    codes = mp_utils.wait_workers(procs, timeout=args.timeout)
    results = []
    for r in range(args.world):
        p = outdir / f"result_rank{r}.json"
        results.append(mp_utils.read_json(p) if p.exists() else {"rank": r, "ok": False})
    print("\n" + "=" * 80)
    print("边界情况结果")
    print("=" * 80)
    all_ok = all(r.get("ok") for r in results) and all(c == 0 for c in codes)
    for r in results:
        for pol, pc in r.get("policies", {}).items():
            for name, c in pc["cases"].items():
                print(f"rank{r['rank']} {pol:10s} {name:38s} {'PASS' if c['pass'] else 'FAIL'} {c}")
        if r.get("fatal"):
            print(f"rank{r['rank']} FATAL {r['fatal']}\n{r.get('traceback','')[-2000:]}")
    if not all_ok:
        print(mp_utils.tail_logs("edge", None, 40))
        print(">>> EDGE CASES FAILED <<<")
        return 1
    mp_utils.write_json(outdir / "summary.json", {"codes": codes, "results": results})
    print(">>> 全部边界情况通过（空/小张量/单元素/共享别名/fp64/r=1 逐位/双策略跨进程逐位）<<<")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()
    if args.worker:
        sys.exit(worker_main(args))
    sys.exit(orchestrate(args))


if __name__ == "__main__":
    main()
