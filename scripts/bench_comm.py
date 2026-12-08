#!/usr/bin/env python3
"""通信量 / 耗时 / 额外内存 实测基准（1 亿参数、4 进程、本机 gloo）。

每个 worker 持有 10 个 (10000, 1000) 的 fp32 张量，合计 100,000,000 个元素
（400 MB 梯度）。每轮先 warmup，再分别计时：

* 压缩同步：``GradientSync(policy=..., ratio=0.01).synchronize(grads)``
  （含选择/EF/打包/集合通信/回写的端到端耗时）；
* 完整同步：对同样大小的独立缓冲区逐张量 ``all_reduce(SUM) + div_(W)``。

另记录：每进程每步发出的逻辑字节数及其占完整梯度字节的比例、
``/proc/net/dev`` 中 lo 接口的实测流量、RSS 阶段差值（库额外内存）、
ru_maxrss、机器负载与线程配置。

用法：
    python scripts/bench_comm.py                         # cyclic, 4 进程
    python scripts/bench_comm.py --policy fair_topk --outdir results/bench_fair
    python scripts/bench_comm.py --world 4 --steps 30 --warmup 8

退出码 0 当且仅当：压缩耗时中位数 ≤ 完整同步的 50%、字节比 ≤ 3%、
库额外内存 ≤ 梯度大小的 2 倍（任一 rank 口径）。
"""

from __future__ import annotations

import argparse
import json
import os
import resource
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

PARAMS = 100_000_000
N_TENSORS = 10
SHAPE = (PARAMS // N_TENSORS // 1000, 1000)  # (10000, 1000) -> 10M each


def rss_kb() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return -1


def lo_bytes() -> tuple[int, int]:
    """Return (rx_bytes, tx_bytes) of the loopback interface from /proc/net/dev."""
    for line in Path("/proc/net/dev").read_text().splitlines():
        if ":" not in line:
            continue
        name, rest = line.split(":", 1)
        if name.strip() == "lo":
            fields = rest.split()
            return int(fields[0]), int(fields[8])  # rx bytes, tx bytes
    return 0, 0


def time_loop(fn, steps: int) -> dict:
    ts = []
    for _ in range(steps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts_sorted = sorted(ts)
    med = ts_sorted[len(ts_sorted) // 2]
    return {
        "steps": steps,
        "median_s": med,
        "mean_s": sum(ts) / len(ts),
        "min_s": min(ts),
        "max_s": max(ts),
        "all_s": [round(x, 6) for x in ts],
    }


def worker_main(args: argparse.Namespace) -> int:
    threads = int(os.environ.get("OMP_NUM_THREADS", "2"))
    torch.set_num_threads(threads)
    init_gloo(args.rank, args.world, args.port, timeout_seconds=60.0)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    w = args.world
    g_bytes = PARAMS * 4

    torch.manual_seed(1000 + args.rank)
    grads = [torch.empty(SHAPE, dtype=torch.float32) for _ in range(N_TENSORS)]
    for i, g in enumerate(grads):
        g.normal_(0.0, 0.1, generator=torch.Generator().manual_seed(2000 + args.rank * 31 + i))

    rss_grad = rss_kb()
    loadavg = os.getloadavg()

    gs = GradientSync(default_ratio=0.01, policy=args.policy, on_nonfinite="error")
    # warmup (also allocates all library state / buffers)
    for _ in range(args.warmup):
        res = gs.synchronize(grads, 0.01)
    dist.barrier()
    rss_lib = rss_kb()
    ru_maxrss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    comp = time_loop(lambda: gs.synchronize(grads, 0.01), args.steps)
    # capture the exact accounting of one representative step
    acct = gs.synchronize(grads, 0.01)
    bytes_sent = acct.bytes_sent
    control_bytes = acct.control_bytes
    selected = acct.selected_elements

    # ---- real lo traffic during dedicated windows (host-wide counters) ----
    dist.barrier()
    rx0, tx0 = lo_bytes()
    for _ in range(args.traffic_steps):
        gs.synchronize(grads, 0.01)
    rx1, tx1 = lo_bytes()
    lo_comp = {"rx_delta": rx1 - rx0, "tx_delta": tx1 - tx0,
               "tx_per_step_host": (tx1 - tx0) // max(args.traffic_steps, 1)}

    # ---- baseline: full dense allreduce on equal-size separate buffers ----
    base = [g.clone() for g in grads]
    for _ in range(args.warmup):
        for g in base:
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g.div_(w)
    dist.barrier()
    full = time_loop(
        lambda: [dist.all_reduce(g, op=dist.ReduceOp.SUM) or g.div_(w) for g in base],
        args.steps,
    )
    dist.barrier()
    rx0, tx0 = lo_bytes()
    for _ in range(args.traffic_steps):
        for g in base:
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g.div_(w)
    rx1, tx1 = lo_bytes()
    lo_full = {"rx_delta": rx1 - rx0, "tx_delta": tx1 - tx0,
               "tx_per_step_host": (tx1 - tx0) // max(args.traffic_steps, 1)}

    rss_end = rss_kb()
    result = {
        "rank": args.rank,
        "world": w,
        "policy": args.policy,
        "torch": torch.__version__,
        "threads": threads,
        "cpu_count": os.cpu_count(),
        "loadavg": [round(x, 2) for x in loadavg],
        "params": PARAMS,
        "grad_bytes": g_bytes,
        "shape_per_tensor": list(SHAPE),
        "compressed": comp,
        "full_sync": full,
        "accounted_bytes_per_step": bytes_sent,
        "control_bytes_per_step": control_bytes,
        "selected_elements_per_step": selected,
        "accounted_byte_ratio": bytes_sent / g_bytes,
        "wire_byte_ratio_including_control": (bytes_sent + control_bytes) / g_bytes,
        "rss_after_grads_kb": rss_grad,
        "rss_after_library_warmup_kb": rss_lib,
        "rss_end_kb": rss_end,
        "ru_maxrss_kb": ru_maxrss_kb,
        "library_extra_rss_kb": rss_lib - rss_grad,
        "library_extra_over_grad": (rss_lib - rss_grad) * 1024 / g_bytes,
        "ru_maxrss_over_grad": ru_maxrss_kb * 1024 / g_bytes,
        "lo_compressed": lo_comp,
        "lo_full": lo_full,
    }
    mp_utils.write_json(outdir / f"result_rank{args.rank}.json", result)
    print(
        f"[rank {args.rank}] policy={args.policy} comp_med={comp['median_s']*1000:.1f}ms "
        f"full_med={full['median_s']*1000:.1f}ms ratio={comp['median_s']/full['median_s']:.3f} "
        f"bytes_ratio={bytes_sent/g_bytes:.4f} extra_mem={result['library_extra_over_grad']:.2f}xG "
        f"load={result['loadavg']}",
        flush=True,
    )
    dist.barrier()
    dist.destroy_process_group()
    return 0


def orchestrate(args: argparse.Namespace) -> int:
    mp_utils.ensure_dirs()
    outdir = Path(args.outdir) if args.outdir else mp_utils.RESULTS_DIR / f"bench_{args.policy}"
    outdir.mkdir(parents=True, exist_ok=True)
    for f in outdir.glob("result_rank*.json"):
        f.unlink()
    port = args.port or mp_utils.free_port()
    extra = ["--outdir", str(outdir), "--policy", args.policy,
             "--params", str(args.params), "--steps", str(args.steps),
             "--warmup", str(args.warmup), "--traffic-steps", str(args.traffic_steps)]
    tag = f"bench_{args.policy}"
    print(f"[orchestrator] bench policy={args.policy} world={args.world} params={args.params} port={port}", flush=True)
    procs = mp_utils.spawn_workers("bench_comm.py", args.world, port, extra_args=extra, log_tag=tag)
    codes = mp_utils.wait_workers(procs, timeout=args.timeout)
    print(f"[orchestrator] exit codes: {codes}", flush=True)

    results = []
    for r in range(args.world):
        p = outdir / f"result_rank{r}.json"
        if p.exists():
            results.append(mp_utils.read_json(p))
        else:
            print(mp_utils.tail_logs(tag, r, 60))
            results.append({"rank": r, "fatal": "no result"})
    if any("fatal" in r for r in results) or any(c != 0 for c in codes):
        print(mp_utils.tail_logs(tag, None, 30))
        return 1

    comp_med = max(r["compressed"]["median_s"] for r in results)
    full_med = max(r["full_sync"]["median_s"] for r in results)
    comp_mean = max(r["compressed"]["mean_s"] for r in results)
    full_mean = max(r["full_sync"]["mean_s"] for r in results)
    byte_ratio_max = max(r["accounted_byte_ratio"] for r in results)
    mem_ratio_max = max(r["library_extra_over_grad"] for r in results)
    ru_max_ratio_max = max(r["ru_maxrss_over_grad"] for r in results)
    speed_ratio = comp_med / full_med

    summary = {
        "policy": args.policy,
        "world": args.world,
        "params": args.params,
        "machine": {"cpu_count": results[0]["cpu_count"], "loadavg_rank0": results[0]["loadavg"],
                    "torch": results[0]["torch"], "threads_per_rank": results[0]["threads"]},
        "compressed_median_s_slowest_rank": comp_med,
        "full_median_s_slowest_rank": full_med,
        "time_ratio_comp_over_full_median": speed_ratio,
        "compressed_mean_s_slowest_rank": comp_mean,
        "full_mean_s_slowest_rank": full_mean,
        "time_ratio_mean": comp_mean / full_mean,
        "max_accounted_byte_ratio": byte_ratio_max,
        "byte_limit": 0.03,
        "max_library_extra_mem_over_grad": mem_ratio_max,
        "max_ru_maxrss_over_grad": ru_max_ratio_max,
        "mem_limit": 2.0,
        "per_rank": results,
        "pass_time": speed_ratio <= 0.5,
        "pass_bytes": byte_ratio_max <= 0.03,
        # 库额外内存以“仅持有梯度”到“库 warmup 后”的 RSS 阶段差为准；
        # ru_maxrss 是整个 worker 的峰值（还含基准用的克隆缓冲区与梯度本身），
        # 仅作上下文报告，不参与 2x 判定。
        "pass_memory": mem_ratio_max <= 2.0,
    }
    mp_utils.write_json(outdir / "summary.json", summary)

    print("\n" + "=" * 96)
    print(f"基准结果 policy={args.policy}  1亿参数 / {args.world} 进程 / gloo CPU  "
          f"loadavg={summary['machine']['loadavg_rank0']}")
    print("=" * 96)
    print(f"完整同步  中位数(最慢rank): {full_med*1000:8.1f} ms   均值: {full_mean*1000:8.1f} ms")
    print(f"压缩同步  中位数(最慢rank): {comp_med*1000:8.1f} ms   均值: {comp_mean*1000:8.1f} ms")
    print(f"耗时比 压缩/完整 = {speed_ratio:.3f}  (要求 <= 0.50)  -> {'PASS' if summary['pass_time'] else 'FAIL'}")
    r0 = results[0]
    print(f"每进程每步发出: {r0['accounted_bytes_per_step']/1e6:.2f} MB 逻辑载荷 "
          f"(+控制 {r0['control_bytes_per_step']} B) / 完整梯度 {r0['grad_bytes']/1e6:.0f} MB "
          f"= {byte_ratio_max*100:.2f}%  (要求 <= 3%)  -> {'PASS' if summary['pass_bytes'] else 'FAIL'}")
    print(f"选中元素/步: {r0['selected_elements_per_step']:,}")
    print(f"库额外 RSS: {mem_ratio_max:.2f}x 梯度大小 (阶段差口径); 进程峰值 ru_maxrss: "
          f"{ru_max_ratio_max:.2f}x  (要求 <= 2x)  -> {'PASS' if summary['pass_memory'] else 'FAIL'}")
    for r in results:
        lc, lf = r["lo_compressed"], r["lo_full"]
        print(f"  rank{r['rank']}: RSS {r['rss_after_grads_kb']/1e6:.2f}G->库warmup后 "
              f"{r['rss_after_library_warmup_kb']/1e6:.2f}G; "
              f"lo TX 压缩 {lc['tx_per_step_host']/1e6:.2f} MB/步(整机口径) vs 完整 "
              f"{lf['tx_per_step_host']/1e6:.2f} MB/步")
    ok = summary["pass_time"] and summary["pass_bytes"] and summary["pass_memory"]
    print("\n>>> BENCH", "ALL PASS <<<" if ok else "HAS FAILURE <<<")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--params", type=int, default=PARAMS)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--traffic-steps", type=int, default=10)
    ap.add_argument("--policy", choices=["cyclic", "fair_topk"], default="cyclic")
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--timeout", type=float, default=1800.0)
    args = ap.parse_args()
    if args.worker:
        sys.exit(worker_main(args))
    sys.exit(orchestrate(args))


if __name__ == "__main__":
    main()
