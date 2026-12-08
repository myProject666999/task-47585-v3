"""Exception types for gradsync.

All failures that happen inside a collective are wrapped in ``PeerFailedError``
so that a killed/crashed rank produces a clear, actionable message on every
surviving process instead of a raw gloo/Traceback fragment.
"""

from __future__ import annotations


class GradSyncError(RuntimeError):
    """Base class for all gradsync errors."""


class ConfigurationError(GradSyncError):
    """Invalid construction arguments, gradient list shape/dtype drift, etc."""


class NonFiniteGradientError(GradSyncError):
    """Raised in ``on_nonfinite="error"`` mode when any rank has NaN/Inf.

    The decision is made by a collective consensus, so every rank raises the
    same logical error for the same step (the message lists the bad ranks).
    """

    def __init__(self, step: int, bad_ranks: tuple[int, ...], detail: str = ""):
        self.step = step
        self.bad_ranks = bad_ranks
        msg = (
            f"step {step}: non-finite gradient (NaN/Inf) detected on rank(s) "
            f"{list(bad_ranks)}; all ranks agreed to abort the synchronized step."
        )
        if detail:
            msg += f" ({detail})"
        super().__init__(msg)


class PeerFailedError(GradSyncError):
    """A collective failed because a peer process exited, was killed, or the
    gloo transport connection broke.  Surviving ranks raise this within the
    process-group timeout / transport error window."""


class CollectiveAbortedError(GradSyncError):
    """Internal: a gloo collective raised; wrapped into PeerFailedError."""
