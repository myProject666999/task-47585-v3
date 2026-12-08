#!/usr/bin/env python3
"""10 万步长稳测试：内存平稳 + 持续正确。

4 进程、小模型规模（约 20 万参数，保证 10 万步可在合理时间内跑完）、
r=0.01、fair_topk 策略。每 5000 步：

* 各 rank 记录 /proc/self/status 的 VmRSS 与 ru_maxrss；
* 做一次全局守恒快检（allreduce 残差与本地累计量），相对误差应始终
  ≤ 1e-6（NaN 注入不在本测试中）；
* rank0 把 RSS 序列写到 results/soak/rss_rank<r>.csv。

验收：末尾 RSS 相对首个稳定采样（第 5000 步）的增长 < 10%（无泄漏趋势），
全程无异常、守恒不漂移。可用 --steps 调整（默认 100000）。

    python scripts/soak_100k.py                 # 完整 10 万步
    python scripts/soak_100k.py --steps 20000   # 快速版
"""

from __future__ import annotations

import argparse
import csv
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

CHECK_EVERY = 5000
SHAPES = [(120_000,), (40_000, 4)]  # 120k + 160k = 280k elements


def rss_kb() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return -1


def worker_main(args):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    init_gloo(args.rank, args.world, args.port, timeout_seconds=60.0)
    outdir = mp_utils.RESULTS_DIR / "soak"
    outdir.mkdir(parents=True, exist_ok=True)
    w = args.world
    gs = GradientSync(default_ratio=0.01, policy="fair_topk", fair_fraction=0.35,
                      on_nonfinite="error")
    grads = [torch.zeros(s, dtype=torch.float32) for s in SHAPES]
    used64 = [torch.zeros_like(g, dtype=torch.float64) for g in grads]
    raw64 = [torch.zeros_like(g, dtype=torch.float64) for g in grads]
    rss_rows = []
    t_start = time.time()
    max_rel_cons = 0.0

    for t in range(1, args.steps + 1):
        gen = torch.Generator().manual_seed(2024 + args.rank * 100003 + t * 7919)
        for g in grads:
            g.normal_(0.0, 0.2, generator=gen)
        # 一个持续很小的元素，模拟长期小梯度流
        grads[0][12345] = 1e-4
        raw64[0].add_(grads[0].double())
        raw64[1].add_(grads[1].double())

        res = gs.synchronize(grads, 0.01)
        for i in range(len(grads)):
            used64[i].add_(res.grads[i].double())

        if t % CHECK_EVERY == 0 or t == args.steps:
            rss = rss_kb()
            rss_rows.append({"step": t, "rss_kb": rss,
                             "ru_maxrss_kb": __import__("resource").getrusage(
                                 __import__("resource").RUSAGE_SELF).ru_maxrss})
            # 全局守恒快检：used + mean_residual ≈ mean_raw（raw 为各 rank 本地累计）
            diffs, refs = [], []
            for i in range(len(grads)):
                e64 = gs.residuals()[i].double().clone()
                dist.all_reduce(e64, op=dist.ReduceOp.SUM)
                raw_sum = raw64[i].clone()
                dist.all_reduce(raw_sum, op=dist.ReduceOp.SUM)
                d = used64[i] + e64 / w - raw_sum / w
                diffs.append(d.reshape(-1))
                refs.append((raw_sum / w).reshape(-1))
            rel = torch.cat(diffs).norm().item() / max(torch.cat(refs).norm().item(), 1e-30)
            max_rel_cons = max(max_rel_cons, rel)
            elapsed = time.time() - t_start
            print(f"[rank {args.rank}] step={t} rss={rss/1e6:.2f}GB consRel={rel:.2e} "
                  f"elapsed={elapsed:.0f}s ({t/elapsed:.0f} steps/s)", flush=True)

    csv_path = outdir / f"rss_rank{args.rank}.csv"
    with csv_path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["step", "rss_kb", "ru_maxrss_kb"])
        wr.writeheader()
        wr.writerows(rss_rows)

    first = rss_rows[0]["rss_kb"]
    last = rss_rows[-1]["rss_kb"]
    growth = (last - first) / max(first, 1)
    result = {"rank": args.rank, "steps": args.steps, "rss_rows": rss_rows,
              "rss_first_kb": first, "rss_last_kb": last, "rss_growth_ratio": growth,
              "max_conservation_rel_err": max_rel_cons,
              "elapsed_s": round(time.time() - t_start, 1),
              "pass": growth < 0.10 and max_rel_cons <= 1e-6}
    mp_utils.write_json(outdir / f"result_rank{args.rank}.json", result)
    dist.barrier()
    dist.destroy_process_group()
    print(f"[rank {args.rank}] SOAK done growth={growth*100:.2f}% maxCons={max_rel_cons:.2e} "
          f"pass={result['pass']}", flush=True)
    return 0 if result["pass"] else 2


def orchestrate(args) -> int:
    mp_utils.ensure_dirs()
    outdir = mp_utils.RESULTS_DIR / "soak"
    outdir.mkdir(parents=True, exist_ok=True)
    for f in outdir.glob("result_rank*.json"):
        f.unlink()
    port = args.port or mp_utils.free_port()
    procs = mp_utils.spawn_workers(
        "soak_100k.py", args.world, port,
        extra_args=["--steps", str(args.steps)], log_tag="soak",
    )
    codes = mp_utils.wait_workers(procs, timeout=args.timeout)
    results = [mp_utils.read_json(outdir / f"result_rank{r}.json") for r in range(args.world)]
    print("\n" + "=" * 80 + f"\n10 万步长稳结果（steps={args.steps}）\n" + "=" * 80)
    all_ok = all(r["pass"] for r in results) and all(c == 0 for c in codes)
    for r in results:
        print(f"rank{r['rank']}: RSS {r['rss_first_kb']/1e6:.3f}G -> {r['rss_last_kb']/1e6:.3f}G "
              f"增长={r['rss_growth_ratio']*100:.2f}% 最大守恒误差={r['max_conservation_rel_err']:.2e} "
              f"耗时={r['elapsed_s']}s -> {'PASS' if r['pass'] else 'FAIL'}")
    mp_utils.write_json(outdir / "summary.json", {"results": results, "codes": codes})
    if not all_ok:
        print(mp_utils.tail_logs("soak", None, 40))
        print(">>> SOAK FAILED <<<")
        return 1
    print(">>> SOAK PASS —— 内存平稳（增长 <10%），守恒不漂移 <<<")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--timeout", type=float, default=7200.0)
    args = ap.parse_args()
    if args.worker:
        sys.exit(worker_main(args))
    sys.exit(orchestrate(args))


if __name__ == "__main__":
    main()
