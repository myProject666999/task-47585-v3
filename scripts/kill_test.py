#!/usr/bin/env python3
"""kill -9 故障注入验收。

编排器起 4 个常驻同步 worker（每步都在 gloo 集合通信里），等全部 ready 后
对 rank 2 发 SIGKILL，然后测量其余 3 个进程的退出延迟与退出码，并检查它们
的日志里是否有明确的错误信息（PeerFailedError / gloo 连接中断 / GS_KILL_FATAL）。

硬指标：其余进程在 kill 后 30 秒内全部以非 0 退出，且错误信息可读。

    python scripts/kill_test.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gradsync import GradientSync, init_gloo, PeerFailedError  # noqa: E402
import mp_utils  # noqa: E402

KILLED_RANK = 2
DEADLINE_S = 30.0
PG_TIMEOUT_S = 15.0


def worker_main(args: argparse.Namespace) -> int:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        init_gloo(args.rank, args.world, args.port, timeout_seconds=PG_TIMEOUT_S)
        gs = GradientSync(default_ratio=0.01, policy="cyclic", on_nonfinite="error")
        grads = [torch.zeros(200_000, dtype=torch.float32),
                 torch.zeros(100_000, dtype=torch.float32)]
        pid = os.getpid()
        ready = {"rank": args.rank, "pid": pid, "ready_at": time.time()}
        mp_utils.write_json(outdir / f"ready_rank{args.rank}.json", ready)
        print(f"READY rank={args.rank} pid={pid} port={args.port} (entering sync loop)",
              flush=True)
        t = 0
        while True:
            t += 1
            gen = torch.Generator().manual_seed(99 + args.rank * 100003 + t * 7919)
            for g in grads:
                g.normal_(0.0, 0.1, generator=gen)
            gs.synchronize(grads, 0.01)
            if t % 200 == 0:
                print(f"HEARTBEAT rank={args.rank} step={t}", flush=True)
    except PeerFailedError as e:
        print(f"GS_KILL_FATAL rank={args.rank} type=PeerFailedError: {e}", flush=True)
        return 11
    except Exception as e:  # noqa: BLE001
        print(f"GS_KILL_FATAL rank={args.rank} type={type(e).__name__}: {e}", flush=True)
        return 1
    finally:
        try:
            import torch.distributed as dist
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def orchestrate(args: argparse.Namespace) -> int:
    mp_utils.ensure_dirs()
    outdir = mp_utils.RESULTS_DIR / "kill"
    outdir.mkdir(parents=True, exist_ok=True)
    for f in outdir.glob("ready_rank*.json"):
        f.unlink()
    for f in outdir.glob("result*.json"):
        f.unlink()

    port = args.port or mp_utils.free_port()
    procs = mp_utils.spawn_workers(
        "kill_test.py", args.world, port,
        extra_args=["--outdir", str(outdir)], log_tag="kill",
    )

    # 等 4 个 ready 文件
    ready_deadline = time.time() + 90
    ready_ranks = set()
    while time.time() < ready_deadline and len(ready_ranks) < args.world:
        for r in range(args.world):
            if (outdir / f"ready_rank{r}.json").exists():
                ready_ranks.add(r)
        if len(ready_ranks) < args.world:
            time.sleep(0.5)
    if len(ready_ranks) < args.world:
        print("等待 worker ready 超时：", mp_utils.tail_logs("kill", None, 30))
        for p in procs:
            p.kill()
        return 1
    print(f"[orchestrator] all ranks ready: {sorted(ready_ranks)}; "
          f"PIDs={[p.pid for p in procs]}", flush=True)

    time.sleep(2.0)  # 让所有 worker 进入稳定的集合通信循环
    victim = procs[KILLED_RANK]
    t_kill = time.time()
    print(f"[orchestrator] sending SIGKILL to rank {KILLED_RANK} pid={victim.pid} at "
          f"{t_kill:.3f}", flush=True)
    victim.kill()  # SIGKILL
    victim_rc = victim.wait()
    t_victim_dead = time.time()

    outcomes = []
    ok_all = True
    for r, p in enumerate(procs):
        if r == KILLED_RANK:
            outcomes.append({"rank": r, "role": "killed", "exit_code": victim_rc,
                             "latency_s": round(t_victim_dead - t_kill, 3)})
            continue
        deadline = t_kill + DEADLINE_S
        rc = None
        while time.time() < deadline:
            rc = p.poll()
            if rc is not None:
                break
            time.sleep(0.1)
        t_exit = time.time()
        if rc is None:
            print(f"[orchestrator] rank {r} did NOT exit within {DEADLINE_S}s; killing", flush=True)
            p.kill()
            rc = p.wait()
            latency = DEADLINE_S + (time.time() - deadline)
            exited_in_time = False
        else:
            latency = t_exit - t_kill
            exited_in_time = latency <= DEADLINE_S
        log_path = mp_utils.LOGS_DIR / f"kill_rank{r}.log"
        log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
        clear_error = any(
            marker in log_text
            for marker in ("GS_KILL_FATAL", "PeerFailedError", "Connection closed",
                           "Connection reset", "broken pipe", "RuntimeError",
                           "gloo")
        )
        rank_ok = exited_in_time and rc not in (0, None) and clear_error
        ok_all = ok_all and rank_ok
        outcomes.append({"rank": r, "role": "survivor", "exit_code": rc,
                         "exit_latency_s": round(latency, 3),
                         "_exited_in_30s": exited_in_time,
                         "clear_error_in_log": clear_error,
                         "pass": bool(rank_ok)})
        print(f"[orchestrator] rank {r}: rc={rc} latency={latency:.2f}s "
              f"in_30s={exited_in_time} clear_error={clear_error} -> {'PASS' if rank_ok else 'FAIL'}",
              flush=True)

    # 收尾：确保所有进程退出、关闭日志句柄
    for p in procs:
        if p.poll() is None:
            p.kill()
            p.wait()
        try:
            p._gs_log.close()  # type: ignore[attr-defined]
        except Exception:
            pass

    summary = {"kill_rank": KILLED_RANK, "kill_exit_code": victim_rc,
               "deadline_s": DEADLINE_S, "outcomes": outcomes, "pass": bool(ok_all)}
    mp_utils.write_json(outdir / "summary.json", summary)
    print("\n" + "=" * 80)
    for o in outcomes:
        print(o)
    print("=" * 80)
    print(">>> KILL TEST", "PASS —— 其余进程 30s 内带明确错误退出 <<<" if ok_all
          else "FAILED <<<")
    if not ok_all:
        print(mp_utils.tail_logs("kill", None, 25))
    return 0 if ok_all else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--outdir", type=str, default=None)
    args = ap.parse_args()
    if args.worker:
        sys.exit(worker_main(args))
    sys.exit(orchestrate(args))


if __name__ == "__main__":
    main()
