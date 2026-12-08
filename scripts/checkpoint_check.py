#!/usr/bin/env python3
"""检查点保存/恢复后的逐位连续性验收（跨进程重启）。

三个阶段，每阶段 4 个全新 gloo 进程：

1. ``reference``：不中断地跑 120 步确定性梯度流，把第 61..120 步每个 rank
   拿到的同步梯度逐张量存到 results/checkpoint/ref_rank<r>.pt。
2. ``save``：跑到第 60 步，把 ``gs.state_dict()``（残差 + 轮转游标 + 步数）
   连同 step 存到 checkpoints/ckpt_rank<r>.pt。
3. ``resume``：全新进程、新进程组，加载各自 rank 的检查点，从第 61 步继续
   跑到 120 步，每一步与 reference 同期输出做 ``torch.equal`` 逐位比对。

硬指标：60 步 × 2 个张量 × 4 rank 全部逐位相同（0 不一致）。

    python scripts/checkpoint_check.py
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

SHAPES = [(4096,), (256, 256)]
CKPT_DIR = mp_utils.CKPT_DIR / "checkpoint"
REF_DIR = mp_utils.RESULTS_DIR / "checkpoint"
SPLIT_STEP = 60
END_STEP = 120
POLICY = "fair_topk"
FAIR_FRAC = 0.35


def build_grads():
    return [torch.zeros(s, dtype=torch.float32) for s in SHAPES]


def stream(grads, t, rank):
    """与 reference/save/resume 三次运行完全相同的确定性梯度流。"""
    gen = torch.Generator().manual_seed(0xC0FFEE + rank * 1_000_003 + t * 97_133)
    for i, g in enumerate(grads):
        g.normal_(0.0, 0.3 + 0.1 * i, generator=gen)
    grads[0][17] = 0.02 + 1e-6 * t      # 持续非零的小元素
    grads[1].reshape(-1)[1234] = 1e-4   # 长期很小的梯度


def worker_reference(args):
    torch.set_num_threads(2)
    init_gloo(args.rank, args.world, args.port, timeout_seconds=30.0)
    REF_DIR.mkdir(parents=True, exist_ok=True)
    gs = GradientSync(default_ratio=0.01, policy=POLICY, fair_fraction=FAIR_FRAC)
    grads = build_grads()
    future: dict[int, list[torch.Tensor]] = {}
    for t in range(1, END_STEP + 1):
        stream(grads, t, args.rank)
        res = gs.synchronize(grads, 0.01)
        if t > SPLIT_STEP:
            future[t] = [res.grads[i].detach().cpu().clone() for i in range(len(SHAPES))]
    torch.save(future, REF_DIR / f"ref_rank{args.rank}.pt")
    mp_utils.write_json(REF_DIR / f"ref_rank{args.rank}.json",
                        {"rank": args.rank, "steps_saved": len(future)})
    dist.barrier()
    dist.destroy_process_group()
    print(f"[reference rank {args.rank}] saved {len(future)} future steps", flush=True)
    return 0


def worker_save(args):
    torch.set_num_threads(2)
    init_gloo(args.rank, args.world, args.port, timeout_seconds=30.0)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    gs = GradientSync(default_ratio=0.01, policy=POLICY, fair_fraction=FAIR_FRAC)
    grads = build_grads()
    for t in range(1, SPLIT_STEP + 1):
        stream(grads, t, args.rank)
        gs.synchronize(grads, 0.01)
    ckpt = {"step": SPLIT_STEP, "policy": POLICY, "fair_fraction": FAIR_FRAC,
            "gs": gs.state_dict(),
            "note": "In real training also save model.state_dict() and optimizer.state_dict()."}
    path = CKPT_DIR / f"ckpt_rank{args.rank}.pt"
    torch.save(ckpt, path)
    mp_utils.write_json(CKPT_DIR / f"save_rank{args.rank}.json",
                        {"rank": args.rank, "path": str(path), "gs_step": gs.step})
    dist.barrier()
    dist.destroy_process_group()
    print(f"[save rank {args.rank}] checkpoint -> {path}", flush=True)
    return 0


def worker_resume(args):
    torch.set_num_threads(2)
    init_gloo(args.rank, args.world, args.port, timeout_seconds=30.0)
    ckpt = torch.load(CKPT_DIR / f"ckpt_rank{args.rank}.pt", weights_only=False)
    gs = GradientSync(default_ratio=0.01, policy=ckpt["policy"],
                      fair_fraction=ckpt.get("fair_fraction", FAIR_FRAC))
    gs.load_state_dict(ckpt["gs"])
    ref_future = torch.load(REF_DIR / f"ref_rank{args.rank}.pt", weights_only=False)
    grads = build_grads()
    mismatches = 0
    compared = 0
    first_bad = None
    for t in range(SPLIT_STEP + 1, END_STEP + 1):
        stream(grads, t, args.rank)
        res = gs.synchronize(grads, 0.01)
        for i in range(len(SHAPES)):
            compared += 1
            if not torch.equal(res.grads[i].cpu(), ref_future[t][i]):
                mismatches += 1
                if first_bad is None:
                    diff = (res.grads[i].cpu().double() - ref_future[t][i].double()).abs()
                    first_bad = {"step": t, "tensor": i,
                                 "max_abs_diff": diff.max().item()}
    result = {"rank": args.rank, "compared_tensors": compared, "mismatches": mismatches,
              "first_bad": first_bad, "resumed_gs_step": gs.step,
              "pass": mismatches == 0}
    mp_utils.write_json(REF_DIR / f"resume_rank{args.rank}.json", result)
    print(f"[resume rank {args.rank}] compared={compared} mismatches={mismatches} "
          f"first_bad={first_bad}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if result["pass"] else 2


def run_phase(mode, worker_fn, args, tag):
    port = mp_utils.free_port()
    procs = mp_utils.spawn_workers(
        "checkpoint_check.py", args.world, port,
        extra_args=["--cp-mode", mode], log_tag=f"ckpt_{tag}",
    )
    codes = mp_utils.wait_workers(procs, timeout=args.timeout)
    return codes


def orchestrate(args) -> int:
    mp_utils.ensure_dirs()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)
    for f in CKPT_DIR.glob("ckpt_rank*.pt"):
        f.unlink()
    for f in REF_DIR.glob("*rank*.json"):
        f.unlink()

    print("[ckpt] phase 1/3 reference (uninterrupted 120 steps)", flush=True)
    c1 = run_phase("reference", worker_reference, args, "ref")
    print(f"[ckpt] reference exit codes {c1}", flush=True)
    if any(c != 0 for c in c1):
        print(mp_utils.tail_logs("ckpt_ref", None, 40))
        return 1

    print("[ckpt] phase 2/3 save checkpoint at step 60", flush=True)
    c2 = run_phase("save", worker_save, args, "save")
    print(f"[ckpt] save exit codes {c2}", flush=True)
    if any(c != 0 for c in c2):
        print(mp_utils.tail_logs("ckpt_save", None, 40))
        return 1

    print("[ckpt] phase 3/3 resume from checkpoint in NEW process group", flush=True)
    c3 = run_phase("resume", worker_resume, args, "resume")
    print(f"[ckpt] resume exit codes {c3}", flush=True)

    results = [mp_utils.read_json(REF_DIR / f"resume_rank{r}.json") for r in range(args.world)]
    print("\n" + "=" * 80 + "\n检查点恢复逐位连续性\n" + "=" * 80)
    all_ok = all(r["pass"] for r in results) and all(c == 0 for c in c3)
    for r in results:
        print(f"rank{r['rank']}: compared={r['compared_tensors']} mismatches="
              f"{r['mismatches']} first_bad={r['first_bad']} -> {'PASS' if r['pass'] else 'FAIL'}")
    mp_utils.write_json(REF_DIR / "checkpoint_summary.json", {"resume": results, "codes": c3})
    if not all_ok:
        print(mp_utils.tail_logs("ckpt_resume", None, 40))
        print(">>> CHECKPOINT CHECK FAILED <<<")
        return 1
    print(">>> CHECKPOINT PASS —— 恢复后第 61..120 步与不中断运行逐位相同 <<<")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--cp-mode", choices=["reference", "save", "resume"], default=None)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=1200.0)
    args = ap.parse_args()
    if args.worker:
        if args.cp_mode == "reference":
            sys.exit(worker_reference(args))
        if args.cp_mode == "save":
            sys.exit(worker_save(args))
        if args.cp_mode == "resume":
            sys.exit(worker_resume(args))
        raise SystemExit("--cp-mode required in worker mode")
    sys.exit(orchestrate(args))


if __name__ == "__main__":
    main()
