"""Helpers for launching local gloo process groups (used by the verification
scripts and handy for the acceptance harness).

The library itself never calls ``init_process_group``: the caller owns the
process group (so it works under ``torchrun``, ``torch.multiprocessing.spawn``
or a custom launcher).  These helpers exist so the attached scripts can spawn
4 local processes with a free TCP port and deterministic loopback transport.
"""

from __future__ import annotations

import os
import socket
from datetime import timedelta
from typing import Optional

import torch.distributed as dist


def free_port() -> int:
    """Return a free TCP port on localhost (best-effort, race-free enough for
    a local test launcher that binds immediately after)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def gloo_worker_env(*, loopback: bool = True) -> dict[str, str]:
    """Environment tweaks for single-host gloo runs.

    ``GLOO_SOCKET_IFNAME=lo`` forces gloo's transport onto loopback so that
    measured traffic stays on ``lo`` and kill -9 breaks the connections
    immediately instead of waiting on a NIC timeout.
    """
    env = dict(os.environ)
    if loopback:
        env.setdefault("GLOO_SOCKET_IFNAME", "lo")
        env.setdefault("GLOO_DEVICE_TRANSPORT", "TCP")
    # Avoid oversubscribing the 8-core box when 4 ranks each spin threads.
    env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 4) // 4)))
    env.setdefault("MKL_NUM_THREADS", env["OMP_NUM_THREADS"])
    return env


def init_gloo(
    rank: int,
    world_size: int,
    port: int,
    *,
    master_addr: str = "127.0.0.1",
    timeout_seconds: float = 25.0,
    group_name: Optional[str] = None,
):
    """Initialise the default gloo process group for one local worker.

    Returns the default ``ProcessGroup``.  ``timeout_seconds`` bounds how long
    a collective waits on a dead peer before gloo surfaces an error; the kill
    test requires failure within 30 s, so 25 s leaves margin.
    """
    if dist.is_available() and dist.is_initialized():
        return dist.group.WORLD
    os.environ.setdefault("MASTER_ADDR", master_addr)
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://{master_addr}:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_seconds),
        group_name=group_name or "gradsync",
    )
    return dist.group.WORLD


def barrier_safe() -> None:
    """Barrier that turns transport failures into PeerFailedError via the
    engine's wrapper; small helper for scripts."""
    dist.barrier()
