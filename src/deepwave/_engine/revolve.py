"""Unified Griewank-Walther optimal binomial checkpointing (Revolve).

Provides the single mathematical schedule and reverse-sweep driver shared by
:func:`deepwave.ops.revolve_time_loop` and
:func:`deepwave.checkpointing.run_segments` (with ``checkpoint_schedule="revolve"``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch


def revolve_split(n: int, c: int) -> int:
    """Return optimal Griewank-Walther split ``k`` in ``[1, n - 1]``.

    Given ``n >= 2`` steps/segments and ``c >= 2`` available checkpoint slots
    (including the left endpoint already stored), finds the smallest
    recomputation budget ``r >= 1`` with ``comb(c + r, c) >= n`` and returns
    ``k = comb(c + r - 1, c)`` so ``[start, start + k)`` fits within
    ``beta(c, r - 1)`` and ``[start + k, end)`` fits within
    ``beta(c - 1, r)``.
    """
    r = 1
    while math.comb(c + r, c) < n:
        r += 1
    k = math.comb(c + r - 1, c)
    return max(1, min(n - 1, k))


def binomial_forward_checkpoints(start: int, end: int, c: int) -> set[int]:
    """Return step/segment indices strictly inside ``(start, end)`` to store."""
    pts: set[int] = set()
    cur = start
    rem_c = c
    while end - cur > 1 and rem_c > 1:
        k = revolve_split(end - cur, rem_c)
        cur += k
        pts.add(cur)
        rem_c -= 1
    return pts


class RevolveAdapter(Protocol):
    """Minimal step/segment adapter consumed by :func:`run_revolve_reverse`."""

    def advance_no_grad(self, state: Any, start: int, end: int) -> Any:
        """Advance ``state`` from ``start`` to ``end`` without autograd."""
        ...

    def reverse_step(
        self,
        step_idx: int,
        state: Any,
        grad_state: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor | None, ...]:
        """Differentiate single step ``step_idx`` and return updated state grads."""
        ...

    def pack_checkpoint(self, state: Any) -> Any:
        """Pack ``state`` for storage in a checkpoint slot (e.g. compress/offload)."""
        ...

    def unpack_checkpoint(self, saved: Any) -> Any:
        """Restore a stored checkpoint back to live compute state."""
        ...


def run_revolve_forward(
    initial_state: Any,
    n_steps: int,
    budget: int,
    *,
    advance_one: Callable[[Any, int], Any],
    pack_checkpoint: Callable[[Any], Any],
) -> tuple[Any, dict[int, Any]]:
    """Run one no-grad forward sweep storing at most ``budget - 1`` checkpoints.

    Slot ``0`` (``initial_state``) is assumed stored separately by the caller
    (e.g. via ``ctx.save_for_backward``). Returns ``(final_state, interior_ckpts)``
    where ``interior_ckpts`` maps step index ``t in (0, n_steps)`` to its packed
    checkpoint.
    """
    ckpts: dict[int, Any] = {}
    targets = binomial_forward_checkpoints(0, n_steps, budget)
    cur = initial_state
    for t in range(n_steps):
        cur = advance_one(cur, t)
        if (t + 1) in targets:
            ckpts[t + 1] = pack_checkpoint(cur)
    return cur, ckpts


def run_revolve_reverse(
    start: int,
    end: int,
    avail_c: int,
    state_start: Any,
    grad_state: tuple[torch.Tensor | None, ...],
    *,
    interior_ckpts: dict[int, Any],
    adapter: RevolveAdapter,
) -> tuple[torch.Tensor | None, ...]:
    """Recursively backpropagate ``[start, end)`` using binomial checkpointing.

    ``state_start`` and values in ``interior_ckpts`` are stored in packed
    checkpoint representation (via ``adapter.pack_checkpoint``) so compressed or
    offloaded checkpoints never linger uncompressed across recursive frames.
    Entries in ``interior_ckpts`` are popped as soon as they are consumed so
    memory is reclaimed progressively.
    """
    n = end - start
    if n == 1:
        return adapter.reverse_step(
            start, adapter.unpack_checkpoint(state_start), grad_state
        )

    in_range = sorted(t for t in interior_ckpts if start < t < end)
    if in_range:
        # Process right-to-left over already-saved checkpoints so each interval
        # finishes and releases its checkpoint before the preceding one starts.
        right = end
        g = grad_state
        for idx in range(len(in_range) - 1, -1, -1):
            t_ckpt = in_range[idx]
            saved = interior_ckpts.pop(t_ckpt)
            sub_c = max(1, avail_c - (idx + 1))
            g = run_revolve_reverse(
                t_ckpt,
                right,
                sub_c,
                saved,
                g,
                interior_ckpts=interior_ckpts,
                adapter=adapter,
            )
            del saved
            right = t_ckpt
        return run_revolve_reverse(
            start,
            right,
            avail_c,
            state_start,
            g,
            interior_ckpts=interior_ckpts,
            adapter=adapter,
        )

    if avail_c <= 1:
        # Only left endpoint is stored: recompute right-to-left one step at a time.
        g = grad_state
        for t in range(end - 1, start, -1):
            st_t = adapter.advance_no_grad(
                adapter.unpack_checkpoint(state_start), start, t
            )
            g = adapter.reverse_step(t, st_t, g)
            del st_t
        return adapter.reverse_step(start, adapter.unpack_checkpoint(state_start), g)

    # Optimal Griewank-Walther split: advance to ``mid``, pack & checkpoint it,
    # reverse ``[mid, end)`` with ``avail_c - 1``, then reverse ``[start, mid)``
    # with ``avail_c``.
    k = revolve_split(n, avail_c)
    mid = start + k
    st_mid = adapter.advance_no_grad(adapter.unpack_checkpoint(state_start), start, mid)
    packed_mid = adapter.pack_checkpoint(st_mid)
    del st_mid
    g = run_revolve_reverse(
        mid,
        end,
        avail_c - 1,
        packed_mid,
        grad_state,
        interior_ckpts=interior_ckpts,
        adapter=adapter,
    )
    del packed_mid
    return run_revolve_reverse(
        start,
        mid,
        avail_c,
        state_start,
        g,
        interior_ckpts=interior_ckpts,
        adapter=adapter,
    )
