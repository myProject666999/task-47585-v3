"""Shared helpers for the gradsync verification scripts.

Every check script supports two entry modes:

* ``python scripts/foo.py``            -> orchestrator: spawns W worker
  subprocesses (``python scripts/foo.py --worker ...``), collects their JSON
  results and prints a PASS/FAIL summary.
* ``python scripts/foo.py --worker --rank R --world W --port P ...`` -> worker.

Using subprocesses (rather than ``torch.multiprocessing.spawn``) is deliberate:
the kill test needs to SIGKILL one rank and observe the others' exit, and the
checkpoint test needs fresh process groups after restore.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
LOGS_DIR = RESULTS_DIR / "logs"
CKPT_DIR = REPO_ROOT / "checkpoints"


def repo_path(*parts: str) -> str:
    return str(REPO_ROOT.joinpath(*parts))


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(exist_ok=True)


def python_executable() -> str:
    """Prefer the task venv if this script is not already running in it;
    otherwise the current interpreter."""
    cur = Path(sys.executable).resolve()
    return str(cur)


def worker_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    # Each rank gets a small thread budget; W=4 ranks x 2 threads matches
    # the 8-core box and avoids oversubscription during timing runs.
    ncpu = os.cpu_count() or 4
    threads = max(1, ncpu // 4)
    env.setdefault("OMP_NUM_THREADS", str(threads))
    env.setdefault("MKL_NUM_THREADS", str(threads))
    env.setdefault("OPENBLAS_NUM_THREADS", str(threads))
    env.setdefault("GLOO_SOCKET_IFNAME", "lo")
    env.setdefault("GLOO_DEVICE_TRANSPORT", "TCP")
    return env


def spawn_workers(
    script_file: str,
    world: int,
    port: int,
    *,
    extra_args: Sequence[str] = (),
    log_tag: str = "worker",
    env: dict[str, str] | None = None,
) -> list[subprocess.Popen]:
    """Spawn ``world`` worker processes running ``script_file`` (absolute or
    repo-relative path).  Each worker's stdout/stderr go to
    ``results/logs/<log_tag>_rank<r>.log``."""
    ensure_dirs()
    script_path = script_file if os.path.isabs(script_file) else repo_path("scripts", script_file)
    procs: list[subprocess.Popen] = []
    base_env = env or worker_env()
    for rank in range(world):
        log_path = LOGS_DIR / f"{log_tag}_rank{rank}.log"
        log_f = open(log_path, "w")  # noqa: SIM115 - kept open for child lifetime
        args = [
            sys.executable,
            script_path,
            "--worker",
            "--rank",
            str(rank),
            "--world",
            str(world),
            "--port",
            str(port),
            *extra_args,
        ]
        p = subprocess.Popen(
            args,
            cwd=str(REPO_ROOT),
            env=base_env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        p._gs_log = log_f  # type: ignore[attr-defined]
        p._gs_log_path = log_path  # type: ignore[attr-defined]
        procs.append(p)
    return procs


def wait_workers(
    procs: Sequence[subprocess.Popen],
    *,
    timeout: float = 900.0,
    kill_on_timeout: bool = True,
) -> list[int]:
    """Wait for all workers; return exit codes.  On timeout kill the whole
    group and raise TimeoutError."""
    deadline = time.time() + timeout
    codes: list[int | None] = [None] * len(procs)
    while time.time() < deadline:
        for i, p in enumerate(procs):
            if codes[i] is None:
                rc = p.poll()
                if rc is not None:
                    codes[i] = rc
        if all(c is not None for c in codes):
            break
        time.sleep(0.2)
    for i, p in enumerate(procs):
        if codes[i] is None:
            if kill_on_timeout:
                p.kill()
            codes[i] = p.wait()
    for p in procs:
        try:
            p._gs_log.close()  # type: ignore[attr-defined]
        except Exception:
            pass
    return [int(c) for c in codes]


def tail_logs(log_tag: str, rank: int | None = None, n: int = 40) -> str:
    out = []
    paths = sorted(LOGS_DIR.glob(f"{log_tag}_rank*.log"))
    if rank is not None:
        paths = [LOGS_DIR / f"{log_tag}_rank{rank}.log"]
    for lp in paths:
        if lp.exists():
            lines = lp.read_text(errors="replace").splitlines()
            out.append(f"===== {lp.name} (last {min(n, len(lines))} lines) =====")
            out.extend(lines[-n:])
    return "\n".join(out)


def write_json(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def free_port() -> int:
    from gradsync.launch import free_port as _fp

    return _fp()
