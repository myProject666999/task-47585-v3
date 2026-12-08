"""gradsync — CPU/gloo gradient synchronization with error-feedback compression.

Public API:

    from gradsync import GradientSync, SyncResult, init_gloo, free_port

    dist.init_process_group("gloo", ...)          # or use init_gloo()
    gs = GradientSync(default_ratio=0.01)
    result = gs.synchronize([p.grad for p in model.parameters()], ratio=0.01)
    if result.skipped:
        continue                                  # all ranks agreed to skip
    for p, g in zip(model.parameters(), result.grads):
        p.grad = g
    optimizer.step()

The library is stateful: one ``GradientSync`` instance per training run keeps
the per-parameter error-feedback residuals and the deterministic fairness
cursors.  Save ``gs.state_dict()`` together with the model/optimizer checkpoint
and restore it with ``gs.load_state_dict(...)`` for bitwise-continuous runs.
"""

from .errors import (
    GradSyncError,
    ConfigurationError,
    NonFiniteGradientError,
    PeerFailedError,
)
from .engine import GradientSync, SyncResult
from .launch import init_gloo, free_port, gloo_worker_env

__all__ = [
    "GradientSync",
    "SyncResult",
    "GradSyncError",
    "ConfigurationError",
    "NonFiniteGradientError",
    "PeerFailedError",
    "init_gloo",
    "free_port",
    "gloo_worker_env",
]

__version__ = "1.0.0"
