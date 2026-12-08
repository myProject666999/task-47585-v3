"""Core gradient synchronization engine.

Two compression policies share the same error-feedback (EF) bookkeeping and
the same NaN consensus / checkpoint machinery:

* ``policy="cyclic"`` (default) -- deterministic coordinated rotating blocks.
  Every rank selects the SAME cyclic block(s) of each tensor (selection
  depends only on ``(n, ratio, cursor)``), packs the accumulated values and
  does ONE small ``all_reduce(SUM)`` on the packed vector.  No indices are
  exchanged, so at r=0.01 the wire payload is ~1 % of the fp32 full gradient
  and the sync cost is dominated by a few full-tensor memory passes rather
  than a 400 MB collective.  Coverage has a hard arithmetic bound
  (``ceil(n/k)`` steps, ~100 at r=0.01 for large tensors).

* ``policy="fair_topk"`` -- per-rank rank-local "half rotating fair block +
  half largest-|accumulated value|" selection, exchanged as packed
  ``(int32 indices, values)`` with two ``all_gather`` collectives and merged
  with deterministic rank-ordered ``index_add_``.  Magnitude awareness tracks
  full synchronization more closely on hard objectives; wire payload at
  r=0.01 is ~2 % of fp32 bytes (indices cost 4 B/slot).

Both policies satisfy the conservation identity (exact in real arithmetic):

    sum_t u_t + mean_r e_r(T) = sum_t mean_r g_{r,t}

where ``u_t`` is the gradient returned to the optimizer and the right-hand
side is the ordinary full-sync cumulative gradient.

Non-finite consensus: before any state is touched, each rank reports whether
its input gradients contain NaN/Inf through a tiny int32 all-gather.  If any
rank reports bad values, all ranks either raise (``on_nonfinite="error"``) or
skip the step without mutating residuals/cursors (``"skip"``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
import torch.distributed as dist

from .errors import ConfigurationError, NonFiniteGradientError, PeerFailedError
from .selection import plan_selection

STATE_FORMAT = "gradsync-state"
STATE_VERSION = 1
_INDEX_DTYPE = torch.int32
_INDEX_BYTES = _INDEX_DTYPE.itemsize  # 4


@dataclass
class SyncResult:
    """Outcome of one :meth:`GradientSync.synchronize` call."""

    grads: list[torch.Tensor]
    skipped: bool
    step: int
    ratio: float
    rank: int
    world_size: int
    policy: str
    selected_elements: int
    full_elements: int
    bytes_sent: int = 0          # application payload bytes handed to gloo
    control_bytes: int = 0      # bytes of the non-finite consensus exchange
    nonfinite_ranks: tuple[int, ...] = ()
    skip_reason: Optional[str] = None

    @property
    def wire_bytes(self) -> int:
        return self.bytes_sent + self.control_bytes

    def payload_byte_ratio(self, full_grad_bytes: int) -> float:
        if full_grad_bytes <= 0:
            return 0.0
        return self.bytes_sent / float(full_grad_bytes)


@dataclass
class _Slot:
    pos: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    numel: int
    residual: torch.Tensor
    cursor: int = 0


class GradientSync:
    """Stateful compressed gradient synchronizer for a gloo process group.

    Parameters
    ----------
    default_ratio:
        Send ratio used when ``synchronize(grads)`` is called without an
        explicit ratio.  Must be in ``(0, 1]``; ``1.0`` is the exact dense
        full-synchronization path (bitwise identical to a plain
        ``all_reduce(SUM) + div_(world_size)``).
    policy:
        ``"cyclic"`` (default) or ``"fair_topk"``; see module docstring.
    on_nonfinite:
        ``"skip"`` (default): consensus non-finite step -> every rank returns
        ``SyncResult(skipped=True)`` with state untouched.  ``"error"``: every
        rank raises :class:`NonFiniteGradientError`.
    group:
        Optional explicit process group (default: global WORLD).
    """

    def __init__(
        self,
        default_ratio: float = 0.01,
        *,
        policy: str = "fair_topk",
        fair_fraction: float = 0.35,
        on_nonfinite: str = "skip",
        group: Optional[Any] = None,
    ) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise ConfigurationError(
                "torch.distributed is not initialized. Call "
                "torch.distributed.init_process_group(backend='gloo', ...) "
                "(or gradsync.init_gloo(...)) before constructing GradientSync."
            )
        if policy not in ("cyclic", "fair_topk"):
            raise ConfigurationError(f"policy must be 'cyclic' or 'fair_topk', got {policy!r}")
        if not 0.0 < float(fair_fraction) <= 1.0:
            raise ConfigurationError("fair_fraction must be in (0, 1]")
        if on_nonfinite not in ("skip", "error"):
            raise ConfigurationError(
                f"on_nonfinite must be 'skip' or 'error', got {on_nonfinite!r}"
            )
        self.default_ratio = float(default_ratio)
        self._validate_ratio(self.default_ratio)
        self.policy = policy
        self.fair_fraction = float(fair_fraction)
        self.on_nonfinite = on_nonfinite
        self.group = group

        self.rank = int(dist.get_rank(group))
        self.world_size = int(dist.get_world_size(group))

        self._slots: list[_Slot] = []
        self._last_groups: list[list[int]] = []
        self._restored: Optional[dict[str, Any]] = None

        self.step = 0
        self.total_bytes_sent = 0
        self.total_control_bytes = 0
        self.skip_count = 0
        self.nonfinite_steps: list[tuple[int, tuple[int, ...]]] = []

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _validate_ratio(ratio: float) -> None:
        r = float(ratio)
        if not math.isfinite(r) or r <= 0.0 or r > 1.0:
            raise ConfigurationError(f"send ratio must be finite in (0, 1], got {ratio!r}")

    @staticmethod
    def _work_dtype(g: torch.Tensor) -> torch.dtype:
        if g.dtype in (torch.float16, torch.bfloat16):
            return torch.float32
        return g.dtype

    def _ensure_slots(self, grads: Sequence[torch.Tensor]) -> None:
        if self._slots:
            if len(self._slots) != len(grads):
                raise ConfigurationError(
                    f"gradient list length changed: {len(self._slots)} -> {len(grads)}; "
                    f"one residual slot is tracked per parameter position."
                )
            for slot, g in zip(self._slots, grads):
                if tuple(g.shape) != slot.shape or g.dtype != slot.dtype:
                    raise ConfigurationError(
                        f"gradient slot {slot.pos} changed shape/dtype: was "
                        f"{slot.shape}/{slot.dtype}, got {tuple(g.shape)}/{g.dtype}; "
                        f"parameter structure must be stable across steps."
                    )
            return

        for pos, g in enumerate(grads):
            if not isinstance(g, torch.Tensor):
                raise ConfigurationError(f"gradient at position {pos} is not a Tensor")
            if g.device.type != "cpu":
                raise ConfigurationError(
                    f"gradsync only supports CPU tensors (gloo), got {g.device} at position {pos}."
                )
            if not g.is_floating_point():
                raise ConfigurationError(
                    f"gradient at position {pos} has dtype {g.dtype}; only floating-point gradients are supported."
                )
            wd = self._work_dtype(g)
            self._slots.append(
                _Slot(
                    pos=pos,
                    shape=tuple(g.shape),
                    dtype=g.dtype,
                    numel=int(g.numel()),
                    residual=torch.zeros(g.shape, dtype=wd, device=g.device),
                    cursor=0,
                )
            )

        if self._restored is not None:
            for saved in self._restored.get("slots", []):
                pos = int(saved["pos"])
                if 0 <= pos < len(self._slots):
                    slot = self._slots[pos]
                    res = saved["residual"]
                    if tuple(res.shape) == slot.residual.shape and res.dtype == slot.residual.dtype:
                        slot.residual.copy_(res.detach().to(slot.residual.dtype))
                        slot.cursor = int(saved.get("cursor", 0))
            self.step = int(self._restored.get("step", self.step))
            self._restored = None

    @staticmethod
    def _alias_groups(grads: Sequence[torch.Tensor]) -> list[list[int]]:
        """Group positions referencing the same storage (shared/tied params).
        The first position of each group is the canonical slot."""
        ptr_to_group: dict[int, int] = {}
        groups: list[list[int]] = []
        for i, g in enumerate(grads):
            key = int(g.data_ptr())
            if key in ptr_to_group:
                groups[ptr_to_group[key]].append(i)
            else:
                ptr_to_group[key] = len(groups)
                groups.append([i])
        return groups

    # ------------------------------------------------------------- checkpoint
    def state_dict(self) -> dict[str, Any]:
        return {
            "format": STATE_FORMAT,
            "version": STATE_VERSION,
            "step": self.step,
            "default_ratio": self.default_ratio,
            "policy": self.policy,
            "rank": self.rank,
            "world_size": self.world_size,
            "on_nonfinite": self.on_nonfinite,
            "slots": [
                {
                    "pos": s.pos,
                    "shape": list(s.shape),
                    "dtype": str(s.dtype).removeprefix("torch."),
                    "cursor": int(s.cursor),
                    "residual": s.residual.detach().cpu().clone(),
                }
                for s in self._slots
            ],
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        """Restore :meth:`state_dict` output (before or after first sync)."""
        if not isinstance(sd, dict) or sd.get("format") != STATE_FORMAT:
            raise ConfigurationError("invalid gradsync state_dict: missing 'gradsync-state' marker")
        if int(sd.get("world_size", self.world_size)) != self.world_size:
            raise ConfigurationError("checkpoint world_size does not match the current process group")
        if sd.get("policy", self.policy) != self.policy:
            raise ConfigurationError(
                f"checkpoint policy {sd.get('policy')!r} != current policy {self.policy!r}; "
                f"restore with the same policy used for the checkpoint."
            )
        self.step = int(sd.get("step", 0))
        self._restored = sd
        if self._slots:
            for saved in sd.get("slots", []):
                pos = int(saved["pos"])
                if 0 <= pos < len(self._slots):
                    slot = self._slots[pos]
                    res = saved["residual"]
                    if tuple(res.shape) == slot.residual.shape and res.dtype == slot.residual.dtype:
                        slot.residual.copy_(res.detach().to(slot.residual.dtype))
                        slot.cursor = int(saved.get("cursor", 0))
            self._restored = None

    def residuals(self) -> list[torch.Tensor]:
        """Live residual buffers of canonical tensors from the last call, in
        first-occurrence order.  Diagnostic/conservation hook."""
        if not self._last_groups:
            raise ConfigurationError("call synchronize() before residuals()")
        return [self._slots[grp[0]].residual for grp in self._last_groups]

    # -------------------------------------------------------------- collectives
    def _all_gather(self, send: torch.Tensor, recv_list: list[torch.Tensor], what: str) -> None:
        try:
            dist.all_gather(recv_list, send, group=self.group)
        except RuntimeError as exc:
            raise PeerFailedError(
                f"gloo all_gather failed during {what} on rank {self.rank} "
                f"(world={self.world_size}); a peer process likely exited or was "
                f"killed -9. Underlying error: {exc}"
            ) from exc

    def _all_reduce(self, t: torch.Tensor, what: str) -> None:
        try:
            dist.all_reduce(t, op=dist.ReduceOp.SUM, group=self.group)
        except RuntimeError as exc:
            raise PeerFailedError(
                f"gloo all_reduce failed during {what} on rank {self.rank} "
                f"(world={self.world_size}); a peer process likely exited or was "
                f"killed -9. Underlying error: {exc}"
            ) from exc

    def _nonfinite_consensus(self, grads: Sequence[torch.Tensor]) -> tuple[int, tuple[int, ...]]:
        bad_local = 0
        for g in grads:
            if not bool(torch.isfinite(g).all()):
                bad_local = 1
                break
        flag = torch.tensor([bad_local], dtype=_INDEX_DTYPE)
        flags = [torch.empty(1, dtype=_INDEX_DTYPE) for _ in range(self.world_size)]
        self._all_gather(flag, flags, "non-finite consensus")
        bad_ranks = tuple(r for r, f in enumerate(flags) if int(f.item()) != 0)
        return bad_local, bad_ranks

    # ------------------------------------------------------------- policy: cyclic
    @staticmethod
    def _cyclic_block(n: int, r: float, cursor: int) -> tuple[int, int, int]:
        """Return ``(start, width, new_cursor)`` for the coordinated cyclic
        block.  Blocks tile ``[0, n)`` with width ``k = clamp(round(r*n),1,n)``
        and the cursor resets to 0 after the tail block.  For ``r*n < 1``
        (tiny tensor) the whole tensor is sent."""
        if n <= 0:
            return 0, 0, 0
        if r >= 1.0 or r * n < 1.0:
            return 0, n, 0
        k = int(math.floor(r * n + 0.5))
        k = max(1, min(n, k))
        start = int(cursor)
        if start >= n:
            start = 0
        width = min(k, n - start)
        new_cursor = start + width
        if new_cursor >= n:
            new_cursor = 0
        return start, width, new_cursor

    def _sync_cyclic(
        self,
        grads: list[torch.Tensor],
        groups: list[list[int]],
        r: float,
        step: int,
        control_bytes: int,
        full_elements: int,
        full_bytes: int,
    ) -> SyncResult:
        # Pass 1: EF accumulation + coordinated block selection.  The block
        # coordinates/counts are deterministic from (n, r, cursor), so all
        # ranks build byte-identical segment layouts and one all_reduce on the
        # packed values is enough (no indices, no all_gather).
        pieces: list[tuple[int, int, int, torch.dtype, int, torch.Tensor]] = []
        k_total = 0
        val_dtype: Optional[torch.dtype] = None
        for grp in groups:
            canon = grp[0]
            g = grads[canon]
            slot = self._slots[canon]
            n = slot.numel
            if n == 0:
                continue
            wd = self._work_dtype(g)
            if val_dtype is None:
                val_dtype = wd
            elif val_dtype != wd:
                raise ConfigurationError(
                    "all gradient tensors in one call must share one floating dtype "
                    "(mixed dtype lists are unsupported); call synchronize() per dtype group."
                )
            slot.residual.add_(g.to(wd) if g.dtype != wd else g)
            vflat = slot.residual.reshape(-1)

            start, width, new_cursor = self._cyclic_block(n, r, slot.cursor)
            slot.cursor = new_cursor
            block = vflat[start:start + width]
            vals = block.clone()       # packed payload for this segment
            block.zero_()             # flushed coordinates leave the residual

            pieces.append((canon, width, n, wd, start, vals))
            k_total += width

        send = torch.empty(k_total, dtype=val_dtype or torch.float32)
        seg: list[tuple[int, int, int, int, torch.dtype, int]] = []
        pos = 0
        for canon, width, n, wd, blk_start, vals in pieces:
            send[pos:pos + width].copy_(vals)
            seg.append((canon, pos, width, n, wd, blk_start))
            pos += width

        self._all_reduce(send, "cyclic packed values")
        send.div_(self.world_size)

        # Pass 2: write the synchronized block back into the (zeroed) caller
        # gradient tensors; unselected coordinates stay exactly zero.
        for canon, sp, width, n, wd, blk_start in seg:
            g = grads[canon]
            g.zero_()
            if wd == g.dtype:
                g.reshape(-1)[blk_start:blk_start + width].copy_(
                    send[sp:sp + width]
                )
            else:
                tmp = torch.zeros(n, dtype=wd, device=g.device)
                tmp[blk_start:blk_start + width].copy_(send[sp:sp + width])
                g.copy_(tmp.reshape(g.shape).to(g.dtype))

        data_bytes = k_total * (val_dtype.itemsize if val_dtype is not None else 4)
        self.total_bytes_sent += data_bytes
        return SyncResult(
            grads=grads, skipped=False, step=step, ratio=r, rank=self.rank,
            world_size=self.world_size, policy=self.policy,
            selected_elements=k_total, full_elements=full_elements,
            bytes_sent=data_bytes, control_bytes=control_bytes,
        )

    # ------------------------------------------------- policy: fair_topk (kept)
    def _sync_fair_topk(
        self,
        grads: list[torch.Tensor],
        groups: list[list[int]],
        r: float,
        step: int,
        control_bytes: int,
        full_elements: int,
        full_bytes: int,
    ) -> SyncResult:
        packed: list[tuple[int, int, int, torch.Tensor, torch.dtype]] = []
        seg_meta: list[tuple[int, int, int, torch.dtype]] = []
        k_total = 0
        dtypes_present: set[torch.dtype] = set()
        for grp in groups:
            canon = grp[0]
            g = grads[canon]
            slot = self._slots[canon]
            n = slot.numel
            if n == 0:
                continue
            wd = self._work_dtype(g)
            if slot.residual.dtype != wd:
                slot.residual = torch.zeros(g.shape, dtype=wd, device=g.device)
            slot.residual.add_(g.to(wd) if g.dtype != wd else g)
            vflat = slot.residual.reshape(-1)
            plan = plan_selection(vflat, r, slot.cursor, fair_fraction=self.fair_fraction)
            slot.cursor = plan.cursor
            sel_idx = plan.indices
            sel_vals = vflat[sel_idx].clone()
            vflat[sel_idx] = 0
            k = int(plan.k)
            if n > (1 << 31) - 1:
                raise ConfigurationError(
                    f"tensor at position {canon} has {n} elements > 2^31-1; split it."
                )
            packed.append((canon, k_total, k, sel_idx, sel_vals, wd))  # type: ignore[arg-type]
            seg_meta.append((canon, k_total, k, wd))
            dtypes_present.add(wd)
            k_total += k

        if len(dtypes_present) > 1:
            raise ConfigurationError(
                "all gradient tensors in one call must share one floating dtype; "
                "call synchronize() per dtype group."
            )
        val_dtype = next(iter(dtypes_present)) if dtypes_present else torch.float32
        send_idx = torch.empty(k_total, dtype=_INDEX_DTYPE)
        send_val = torch.empty(k_total, dtype=val_dtype)
        for canon, start, k, sel_idx, sel_vals, wd in packed:
            send_idx[start:start + k].copy_(sel_idx.to(_INDEX_DTYPE))
            send_val[start:start + k].copy_(sel_vals.to(val_dtype))

        recv_idx = [torch.empty(k_total, dtype=_INDEX_DTYPE) for _ in range(self.world_size)]
        recv_val = [torch.empty(k_total, dtype=val_dtype) for _ in range(self.world_size)]
        self._all_gather(send_idx, recv_idx, "sparse indices")
        self._all_gather(send_val, recv_val, "sparse values")

        for canon, start, k, wd in seg_meta:
            g = grads[canon]
            n = self._slots[canon].numel
            if k == 0:
                continue
            if wd == g.dtype:
                g.zero_()
                target = g.reshape(-1)
            else:
                target = torch.zeros(n, dtype=wd, device=g.device)
            for q in range(self.world_size):
                idx_q = recv_idx[q][start:start + k].to(torch.int64)
                val_q = recv_val[q][start:start + k]
                target.index_add_(0, idx_q, val_q)
            target.div_(self.world_size)
            if wd != g.dtype:
                g.copy_(target.reshape(g.shape).to(g.dtype))

        data_bytes = k_total * (_INDEX_BYTES + val_dtype.itemsize)
        self.total_bytes_sent += data_bytes
        return SyncResult(
            grads=grads, skipped=False, step=step, ratio=r, rank=self.rank,
            world_size=self.world_size, policy=self.policy,
            selected_elements=k_total, full_elements=full_elements,
            bytes_sent=data_bytes, control_bytes=control_bytes,
        )

    # ------------------------------------------------------------------ main
    def synchronize(
        self,
        grads: Sequence[torch.Tensor] | torch.Tensor,
        ratio: Optional[float] = None,
        *,
        on_nonfinite: Optional[str] = None,
    ) -> SyncResult:
        """Synchronize one training step.  See class docstring."""
        if isinstance(grads, torch.Tensor):
            grads = [grads]
        grads = list(grads)
        if len(grads) == 0:
            raise ConfigurationError("grads list is empty; pass at least one gradient tensor")

        r = self.default_ratio if ratio is None else float(ratio)
        self._validate_ratio(r)
        mode = self.on_nonfinite if on_nonfinite is None else on_nonfinite
        if mode not in ("skip", "error"):
            raise ConfigurationError(f"on_nonfinite must be 'skip' or 'error', got {mode!r}")

        self._ensure_slots(grads)
        self.step += 1
        step = self.step
        groups = self._alias_groups(grads)
        self._last_groups = groups

        full_elements = sum(int(grads[g[0]].numel()) for g in groups)
        full_bytes = sum(grads[g[0]].numel() * grads[g[0]].element_size() for g in groups)

        # ---- NaN/Inf consensus before any state mutation ----
        _, bad_ranks = self._nonfinite_consensus(grads)
        control_bytes = _INDEX_BYTES
        self.total_control_bytes += control_bytes
        if bad_ranks:
            self.skip_count += 1
            self.nonfinite_steps.append((step, bad_ranks))
            if mode == "error":
                raise NonFiniteGradientError(step, bad_ranks)
            return SyncResult(
                grads=list(grads), skipped=True, step=step, ratio=r, rank=self.rank,
                world_size=self.world_size, policy=self.policy,
                selected_elements=0, full_elements=full_elements,
                bytes_sent=0, control_bytes=control_bytes,
                nonfinite_ranks=bad_ranks,
                skip_reason=f"non-finite gradient on ranks {list(bad_ranks)}; step skipped by consensus",
            )

        # ---- ratio == 1: exact dense path, bitwise == plain full sync ----
        if r >= 1.0:
            for grp in groups:
                canon = grp[0]
                g = grads[canon]
                slot = self._slots[canon]
                if slot.residual.numel() > 0 and bool(slot.residual.any()):
                    g.add_(slot.residual.to(g.dtype))
                if g.numel() > 0:
                    self._all_reduce(g, f"ratio=1 dense all_reduce slot {canon}")
                    g.div_(self.world_size)
                slot.residual.zero_()
            self.total_bytes_sent += full_bytes
            return SyncResult(
                grads=grads, skipped=False, step=step, ratio=r, rank=self.rank,
                world_size=self.world_size, policy=self.policy,
                selected_elements=full_elements, full_elements=full_elements,
                bytes_sent=full_bytes, control_bytes=control_bytes,
            )

        # All tensors are empty: the consensus exchange above already kept
        # the ranks in lockstep; there is no payload to synchronize.
        if full_elements == 0:
            return SyncResult(
                grads=grads, skipped=False, step=step, ratio=r, rank=self.rank,
                world_size=self.world_size, policy=self.policy,
                selected_elements=0, full_elements=0,
                bytes_sent=0, control_bytes=control_bytes,
            )

        if self.policy == "cyclic":
            return self._sync_cyclic(
                grads, groups, r, step, control_bytes, full_elements, full_bytes
            )
        return self._sync_fair_topk(
            grads, groups, r, step, control_bytes, full_elements, full_bytes
        )

    sync = synchronize
