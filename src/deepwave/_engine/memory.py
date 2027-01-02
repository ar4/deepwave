"""Pre-flight storage checks and memory footprint estimation."""

import importlib
import itertools
import math
import sys
from collections import abc
from collections.abc import Callable
from typing import Any, cast

import torch

from deepwave._engine.discretise import set_accuracy, set_pml_width
from deepwave._engine.spec import PropagatorSpec
from deepwave._engine.validation import check_strict_int
from deepwave._exceptions import DeepwaveTypeError, DeepwaveValueError
from deepwave._storage import (
    STORAGE_DEFAULT,
    ResolvedStorage,
    quantised_shot_bytes,
    resolve_storage_arguments,
    warn_if_default_disk_path,
    warn_if_storage_path_too_small,
)
from deepwave._storage import StorageMode as _StorageModeEnum
from deepwave._storage import storage_mode_enum as _storage_mode_enum
from deepwave.types import MemoryEstimate, StorageLike, StorageMode, StoragePath


def _storage_preflight(
    storage: ResolvedStorage | None,
    propagator_name: str | None,
    models: abc.Sequence[torch.Tensor],
    model_names: abc.Sequence[str],
    padded_models: abc.Sequence[torch.Tensor],
    ndims: int,
    n_shots: int,
    nt: int,
    model_gradient_sampling_interval: int,
    dtype: torch.dtype,
    device: torch.device,
    q_n_mechanisms: int,
    accuracy: int,
    pml_width: abc.Sequence[int],
    *,
    is_mpml: bool = False,
    is_pm: bool = False,
    has_callbacks: bool = False,
) -> None:
    """Compute pre-allocation footprint for disk warnings and ``deepwave.plan``."""
    from deepwave import _plan

    probe = _plan.active_probe()
    if storage is None or propagator_name is None:
        return
    wants_disk_warnings = storage.mode == "disk"
    if probe is None and not wants_disk_warnings:
        return

    from deepwave._engine.storage_plan import plan_storage_slots
    from deepwave.introspection import _resolve_spec

    spec = _resolve_spec(propagator_name)
    padded_shape = tuple(int(s) for s in padded_models[0].shape[-ndims:])
    requiring = (
        [name for name, m in zip(model_names, models, strict=True) if m.requires_grad]
        if torch.is_grad_enabled()
        else []
    )
    known = set(_propagator_user_model_names(propagator_name, ndims))
    storage_shot_elements: int | None = None
    if set(requiring) <= known:
        slot_flags, n_model_grads = _grad_flags_for_names(
            propagator_name, requiring, ndims, q_n_mechanisms
        )
        splan = plan_storage_slots(
            spec,
            slot_flags,
            ndims,
            padded_shape,
            accuracy,
            pml_width,
            is_mpml=is_mpml,
            storage_compression=bool(storage.lossy_compression),
            storage_dtype=storage.dtype,
            is_pm=is_pm,
            device_type=device.type,
        )
        n_storage_slots = sum(splan.slot_flags)
        storage_shot_elements = splan.total_shot_elements()
    else:
        n_storage_slots = n_model_grads = len(requiring)

    wf_elems, aux_elems = _wavefield_and_aux_elements(
        spec,
        ndims,
        q_n_mechanisms,
        padded_shape,
        accuracy,
        pml_width,
        is_mpml=is_mpml,
        has_callbacks=has_callbacks,
    )
    memory = _estimate_memory_core(
        padded_shape=padded_shape,
        n_shots=n_shots,
        num_steps_stored=nt // model_gradient_sampling_interval,
        dtype=dtype,
        device=device,
        n_forward_wavefields=_spec_n_wavefields(spec, ndims, q_n_mechanisms),
        forward_wavefield_elements=wf_elems,
        n_storage_slots=n_storage_slots,
        n_model_grads=n_model_grads,
        storage_mode=_storage_mode_enum(storage.mode),
        storage_compression=storage.lossy_compression,
        storage_dtype=storage.dtype,
        n_segments=None if probe is None else probe.n_segments,
        auxiliary_state_elements=aux_elems,
        storage_shot_elements=storage_shot_elements,
    )
    _plan.record_memory(memory)
    if wants_disk_warnings:
        history_bytes = memory["backward_storage_bytes"]
        warn_if_default_disk_path(storage, history_bytes, stacklevel=5)
        warn_if_storage_path_too_small(storage.path, history_bytes, stacklevel=5)


def _spec_n_wavefields(spec: PropagatorSpec, ndim: int, q_n_mechanisms: int) -> int:
    return len(spec.wavefield_names_for(ndim, q_n_mechanisms))


def _wavefield_and_aux_elements(
    spec: PropagatorSpec,
    ndim: int,
    q_n_mechanisms: int,
    padded_shape: abc.Sequence[int],
    accuracy: int,
    pml_width: abc.Sequence[int],
    *,
    is_mpml: bool = False,
    has_callbacks: bool = False,
) -> tuple[int, int]:
    """Return ``(live_padded_wf_elements, halo_trimmed_aux_state_elements)``."""
    from deepwave._engine.storage_plan import plan_pml_slabs

    names = spec.wavefield_names_for(ndim, q_n_mechanisms)
    layout = plan_pml_slabs(
        spec,
        ndim,
        padded_shape,
        accuracy,
        pml_width,
        is_mpml=is_mpml,
        has_callbacks=has_callbacks,
    )
    if layout is not None:
        return (
            sum(math.prod(layout.padded_shape_for(name)) for name in names),
            sum(math.prod(layout.view_shape_for(name)) for name in names),
        )
    fd_total = accuracy - 1 if spec.staggered else accuracy
    view_elements = math.prod(
        max(1, int(padded_shape[d]) - fd_total) for d in range(ndim)
    )
    return (
        len(names) * math.prod(int(s) for s in padded_shape),
        len(names) * view_elements,
    )


def _forward_wavefield_elements(
    spec: PropagatorSpec,
    ndim: int,
    q_n_mechanisms: int,
    padded_shape: abc.Sequence[int],
    accuracy: int,
    pml_width: abc.Sequence[int],
    *,
    is_mpml: bool = False,
    has_callbacks: bool = False,
) -> int:
    """Exact live per-shot padded wavefield elements, accounting for PML slabs."""
    return _wavefield_and_aux_elements(
        spec,
        ndim,
        q_n_mechanisms,
        padded_shape,
        accuracy,
        pml_width,
        is_mpml=is_mpml,
        has_callbacks=has_callbacks,
    )[0]


def _propagator_module(propagator: str) -> Any:
    mod_name = f"deepwave.{propagator}"
    mod = sys.modules.get(mod_name)
    return mod if mod is not None else importlib.import_module(mod_name)


def _propagator_user_model_names(propagator: str, ndim: int) -> tuple[str, ...]:
    module = _propagator_module(propagator)
    per_ndim = getattr(module, "user_model_names", None)
    if per_ndim is not None:
        return tuple(cast("Callable[[int], abc.Sequence[str]]", per_ndim)(ndim))
    return cast("tuple[str, ...]", module.USER_MODEL_NAMES)


def _propagator_models_requiring_grad(
    propagator: str, models: abc.Sequence[torch.Tensor], ndim: int
) -> list[str]:
    flags = cast(
        "Callable[[abc.Sequence[torch.Tensor], int], list[bool]]",
        _propagator_module(propagator).user_model_grad_flags,
    )
    return [
        name
        for name, flag in zip(
            _propagator_user_model_names(propagator, ndim),
            flags(models, ndim),
            strict=True,
        )
        if flag
    ]


def estimate_memory(
    propagator: Callable[..., Any] | str,
    model_shape: abc.Sequence[int],
    nt: int,
    n_shots: int,
    dtype: torch.dtype = torch.float32,
    *,
    accuracy: int = 4,
    pml_width: int | abc.Sequence[int] = 20,
    model_gradient_sampling_interval: int = 1,
    storage: StorageLike = STORAGE_DEFAULT,
    storage_mode: StorageMode | None = None,
    storage_path: StoragePath | None = None,
    storage_compression: bool | None = None,
    n_models_requiring_grad: int | None = None,
    models_requiring_grad: abc.Sequence[str] | None = None,
    q_n_mechanisms: int = 1,
    device: str | torch.device = "cpu",
    n_segments: int | None = None,
) -> MemoryEstimate:
    """Rough byte-size estimate for a propagator call, before running it.

    This is meant to answer "will this run fit in memory" for a proposed
    ``model_shape``/``nt``/``n_shots``/``storage_mode`` *before* spending the
    time to build the tensors and start propagating. It mirrors, as closely as
    is practical without actually allocating anything, the two dominant
    sources of memory use identified for the backward pass:
    ``StorageManager`` (the sampled wavefield history kept for the model
    gradient) and ``allocate_model_gradients`` (the per-thread/per-shot
    scratch buffers used to accumulate that gradient without a race). It also
    gives a (much rougher) figure for the wavefields alive during the forward
    time loop itself.

    **Approximations** (read before trusting the numbers):

    * The number of same-shaped buffers alive at once during the forward
      time loop is equation- and dimensionality-specific (each block below
      is the *total* wavefield count returned by that propagator, both PML
      memory variables included); in 2-D and 3-D, C-PML memory variables are
      allocated as compact boundary slabs rather than full padded grids, so
      ``forward_wavefields_bytes`` reflects the exact compact-slab footprint
      for the given ``propagator`` and dimensionality ``len(model_shape)``
      (examples for the core families; other propagators, including
      ``viscoacoustic`` and ``viscoelastic`` with ``q_n_mechanisms``, use
      their own exact wavefield and relaxation-memory counts):

        - ``scalar`` / ``scalar_born`` background: ``2 + 2 * ndim`` (2-D: 6,
          3-D: 8); ``scalar_born`` (background + scattered): double that
          (2-D: 12, 3-D: 16).
        - ``acoustic``: ``1 + 3 * ndim`` (2-D: 7, 3-D: 10).
        - ``elastic``: 13 (2-D), 27 (3-D).

    * The number of *stored wavefield histories* is not the number of models
      you ask for a gradient for: the engine allocates one
      ``StorageManager`` slot per stored spatial derivative, which for
      ``acoustic`` and ``elastic`` is several slots per model. Name the models
      with ``models_requiring_grad`` and this is filled in exactly, from the
      propagator's own slot function (the one its forward pass uses). Give
      only ``n_models_requiring_grad`` and a worst case over that many models
      is used instead; give neither a propagator nor names and the old
      one-slot-per-model assumption remains, which under-predicts
      ``acoustic``'s density gradient by ``1 + ndim`` times and ``elastic``'s
      three-parameter gradient by 9/3 in 3-D.
    * ``scalar`` with a ``backward_callback`` keeps a *second* full wavefield
      history (the raw forward field the callback is given); that extra copy
      is not modelled here.
    * Like ``StorageManager`` itself, any dtype other than
      ``torch.float32`` is costed as 8 bytes/element (i.e. as if it were
      ``torch.float64``); this matches current Deepwave behaviour but is a
      simplification for exotic dtypes.
    * ``model_shape`` should be your *unpadded* model's spatial shape; this
      function adds the finite-difference (``accuracy // 2`` per side) and
      PML padding itself, the same way ``extract_survey`` does. The
      staggered-grid propagators (``acoustic``, ``elastic``) really pad one
      cell less on the far side of each axis, so for them every per-model
      term here is slightly (about 0.7% per axis at 140 padded cells)
      generous.
    * ``storage_compression=True`` is modelled from ``StorageManager``'s own
      block-quantisation formula (8-per-side blocks, 1 byte/element plus one
      ``dtype_size``-wide scale per block): it shrinks the sampled-history
      term, but ``StorageManager`` always keeps two extra full-size
      single-shot buffers alive alongside the compressed history (for
      building the next block before it is written), so compression's net
      saving is smaller than the raw quantisation ratio, especially at small
      ``n_shots``. Disk-mode host/device splits are not separated into
      different buckets; ``storage_mode="disk"`` reports the total
      (disk history + single-step staging) footprint, including
      ``StorageManager``'s ``store_1a``, codec ``store_2``, and CUDA pinned
      host ``store_3`` staging buffers.
    * This is a static estimate: it does not know about ``survey_pad``
      shrinking the model per shot, per-shot-batched models, or checkpointing
      schemes external to Deepwave.
    * The unmodelled fixed per-call overhead is the propagator's *other*
      full-size buffers: the backward pass's own set of padded wavefields
      (a second copy of the forward set counted above), the padding-removed
      wavefields returned to the caller (alive across ``.backward()``), the
      padded/staggered internal model copies, and one gradient buffer per
      internal model requiring a gradient. It scales with the propagator's
      wavefield and model counts, not with ``nt``, so it matters most for
      3-D elastic at small ``nt``: measured at 96^3, 1 shot, ``nt=40``, it is
      about 0.9 GiB (of which 0.27 GiB is the backward wavefield set, 0.24
      GiB the returned wavefields, 0.19 GiB the internal model copies, 0.09
      GiB the ping-pong buffers and 0.08 GiB the model gradients).
    * Measured against real propagator runs (see :doc:`/troubleshooting`'s
      "Measured accuracy of estimate_memory" table), this estimate
      **under-predicts real peak memory at every configuration tested,
      never over-predicts**: by roughly 4-20% for the default
      ``storage_mode="device"`` uncompressed with the storage slots named
      exactly (``models_requiring_grad``), growing markedly worse (up to
      ~70%) as the modelled terms (sampled history, gradient scratch)
      shrink relative to that fixed per-call overhead -- i.e.
      ``storage_compression=True``, a large
      ``model_gradient_sampling_interval``, and ``storage_mode="cpu"``/
      ``"disk"`` are all directions where the gap widens, as is a short
      ``nt`` on a many-wavefield propagator. Treat the
      returned figure as a lower bound and leave headroom, not a ceiling.
    * ``n_segments=`` is part of that guarantee rather than an exception to
      it. Every term it adds is a floor on what it stands for: the boundary
      states are sized field by field, without the finite-difference halo and
      with the PML memory variables costed as the boundary slabs they are
      stored as, and they are counted once per segment only where a model
      gradient is being computed -- a forward-only segmented run holds one
      state, whatever the segment count. Measured against real peaks on a
      64-cubed ``scalar`` run at segment counts from 2 to 120, with and
      without a model gradient, the figure stayed below the measured peak in
      every case.

    Args:
        propagator: The propagator this call would use: its name, its
            function, or its ``Module`` class. Any of the ten is accepted.
            It is **required**, because every number below depends on it: the
            forward wavefield count comes from its spec, and the
            backward-storage slot count from its own storage-slot rule.
            (It used to be optional, substituting a hard-coded guess of three
            forward wavefields -- a figure no propagator's spec agreed with.)
            Raises ``ValueError`` if it is not one of the recognised
            propagators.
        model_shape: The spatial shape of one (unpadded) model, e.g.
            ``v.shape``.
        nt: The number of user-facing time steps (as passed to the
            propagator, i.e. matching ``source_amplitudes.shape[-1]``).
        n_shots: The number of shots propagated together.
        dtype: The dtype of the model/computation.
        accuracy: The finite-difference accuracy order.
        pml_width: The PML width (int, or one value per face as accepted by
            the propagators).
        model_gradient_sampling_interval: As passed to the propagator.
        storage: The storage policy, as one object: a mode string or a
            :class:`deepwave.Storage`. An alternative spelling for the three
            individual ``storage_*`` arguments, which are permanent and not
            deprecated; passing both spellings raises.
        storage_mode: One of ``"device"``, ``"cpu"``, ``"disk"``, or
            ``"none"`` (``"none"`` estimates 0 for both backward-storage and
            gradient-scratch, matching what ``StorageManager`` actually
            allocates in that mode).
        storage_path: Accepted so that one dict of storage arguments can be
            passed to both this function and the propagator. It does not
            affect any byte count; ``storage_mode="disk"`` estimates the
            total disk-history plus single-step staging footprint (see the
            approximations above).
        storage_compression: As passed to the propagator
            (``device``/``cpu``/``disk`` modes only; ignored, matching
            ``StorageManager``, when ``storage_mode="none"``). **Lossy --
            changes the model gradient.** A :class:`deepwave.Storage` passed
            via ``storage=`` contributes its ``mode``, ``lossy_compression``,
            and ``dtype`` (e.g. ``torch.bfloat16``), all of which affect the
            estimated storage footprint. See :func:`deepwave.elastic`.
        n_models_requiring_grad: How many model tensors require a gradient,
            when you do not want to say which (defaults to 1). With
            ``propagator``, the storage-slot and gradient-buffer counts are
            the worst case over any choice of that many of that propagator's
            models, i.e. an upper bound. Prefer
            ``models_requiring_grad``, which is exact. Raises ``ValueError``
            if negative, if it exceeds the propagator's model count, or if it
            contradicts ``models_requiring_grad``.
        models_requiring_grad: Which models require a gradient, by their
            user-facing argument names: ``"v"`` for ``scalar``; ``"v"`` and
            ``"dv"`` for ``scalar_born``; ``"v"`` and ``"rho"`` for
            ``acoustic``; ``"lamb"``, ``"mu"`` and ``"buoyancy"`` for
            ``elastic``. Any propagator's names are
            :meth:`deepwave.PropagatorSpec.model_names`. All ten propagators
            carry exact storage-slot functions, so the number of stored
            wavefield histories matches what the engine really allocates
            (e.g. ``["v", "rho"]`` in 3-D ``acoustic`` stores four histories,
            not two). Raises ``ValueError`` for an unrecognised or repeated
            name.
        q_n_mechanisms: The number of GSLS relaxation mechanisms, for the
            ``viscoacoustic`` and ``viscoelastic`` propagators, whose
            wavefield count depends on it. Ignored by the other families.
            Defaults to 1.
        device: The device the propagation would run on (only its type, cpu
            vs cuda, matters here).
        n_segments: If given, the number of time segments the run would be
            split into by :func:`deepwave.checkpointing.run_segments` (or by
            the propagator's own ``checkpoint_segments=``). The stored history
            is then divided by ``n_segments`` and an auxiliary-state term added
            for the states held alive between segments. Without it, the
            estimate has no model of checkpointing at all and over-predicts a
            checkpointed run's peak substantially. Held to the same standard
            as the propagator's own spelling of it: a bool or a non-int raises
            ``DeepwaveTypeError``, and a value below 1 or above ``nt`` raises
            ``DeepwaveValueError`` (a run cannot have more segments than time
            steps, and the propagator refuses that too).

            How many auxiliary states this costs depends on whether a model
            gradient is being computed. With one, each segment's state is held
            from the forward pass until that segment is recomputed, so the
            term scales with ``n_segments``. Without one -- no model named in
            ``models_requiring_grad``, or ``n_models_requiring_grad=0`` --
            there is nothing to checkpoint: the segmented driver threads a
            single state forward and drops the previous one, so the term is
            the size of **one** state however many segments there are.

    Returns:
        MemoryEstimate: a dict (see that TypedDict) with the following keys:

            - ``padded_model_shape``: `model_shape` after adding
              finite-difference and PML padding.
            - ``padded_model_elements``: number of elements in one padded
              model.
            - ``n_threads``: the thread count used for the gradient-scratch
              estimate (``torch.get_num_threads()`` on CPU, 1 on CUDA).
            - ``forward_wavefields_bytes``: estimated bytes for the forward
              time-loop wavefields.
            - ``backward_storage_bytes``: estimated bytes for the sampled
              wavefield history kept for the model gradient
              (``StorageManager``).
            - ``gradient_scratch_bytes``: estimated bytes for the
              per-thread/per-shot gradient accumulation buffers
              (``allocate_model_gradients``), one per *internal* model
              requiring a gradient (again more than one per user-facing
              model for ``acoustic``/``elastic``; the gradient buffers
              themselves are part of the unmodelled overhead above).
            - ``auxiliary_state_bytes``: estimated bytes for the segment
              auxiliary states held alive between checkpointed segments. Zero
              unless ``n_segments`` was given and is greater than 1. Each
              state is sized field by field, with the finite-difference halo
              removed and the PML memory variables costed as the boundary
              slabs they are actually stored as, so it is a lower bound on the
              state rather than a full-grid over-estimate of it.
            - ``total_bytes_lower_bound``: the sum of the four components
              above.

    Example:
        >>> import deepwave
        >>> est = deepwave.estimate_memory(
        ...     model_shape=(2301, 751), nt=750, n_shots=115, accuracy=4,
        ...     pml_width=20, propagator="scalar",
        ...     models_requiring_grad=["v"],
        ... )
        >>> est["total_bytes_lower_bound"] / 1e9  # doctest: +SKIP
        648.41...

    (That figure is dominated by ``backward_storage_bytes``, since it stores
    750 full-model snapshots per shot for the gradient -- exactly the cost
    that ``model_gradient_sampling_interval`` or a smaller ``storage_mode``
    lets you trade against recompute or disk I/O; see :doc:`/troubleshooting`.)

    """
    if isinstance(model_shape, (str, bytes)) or not isinstance(
        model_shape, abc.Sequence
    ):
        raise DeepwaveTypeError("model_shape must be a sequence of positive ints.")
    ndims = len(model_shape)
    if ndims == 0:
        raise DeepwaveValueError("model_shape must not be empty.")
    shape_ints: list[int] = []
    for s in model_shape:
        if isinstance(s, bool) or not isinstance(s, int):
            raise DeepwaveTypeError(
                f"model_shape elements must be ints, got {type(s).__name__}."
            )
        if s <= 0:
            raise DeepwaveValueError("model_shape elements must be positive.")
        shape_ints.append(s)
    nt = check_strict_int(nt, "nt")
    if nt < 0:
        raise DeepwaveValueError("nt must be non-negative.")
    n_shots = check_strict_int(n_shots, "n_shots")
    if n_shots <= 0:
        raise DeepwaveValueError("n_shots must be positive.")
    if not isinstance(dtype, torch.dtype):
        raise DeepwaveTypeError(
            f"dtype must be a torch.dtype, got {type(dtype).__name__}."
        )
    if dtype not in (torch.float32, torch.float64):
        raise DeepwaveValueError(
            f"dtype must be torch.float32 or torch.float64, got {dtype}."
        )
    try:
        resolved_device = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise DeepwaveValueError(f"Invalid device {device!r}: {exc}") from exc
    model_gradient_sampling_interval = check_strict_int(
        model_gradient_sampling_interval, "model_gradient_sampling_interval"
    )
    if model_gradient_sampling_interval < 1:
        raise DeepwaveValueError("model_gradient_sampling_interval must be >= 1.")
    if n_models_requiring_grad is not None:
        n_models_requiring_grad = check_strict_int(
            n_models_requiring_grad, "n_models_requiring_grad"
        )
        if n_models_requiring_grad < 0:
            raise DeepwaveValueError("n_models_requiring_grad must be non-negative.")
    q_n_mechanisms = check_strict_int(q_n_mechanisms, "q_n_mechanisms", min_value=1)

    if n_segments is not None:
        if isinstance(n_segments, bool):
            raise DeepwaveTypeError(
                "n_segments must be an int (a number of time segments), not a "
                f"bool, but got {n_segments!r}."
            )
        if not isinstance(n_segments, int):
            raise DeepwaveTypeError(
                "n_segments must be an int (a number of time segments), but got "
                f"{n_segments!r}."
            )
        if n_segments < 1:
            raise DeepwaveValueError(
                "n_segments must be a positive int (a number of time segments), but "
                f"got {n_segments!r}."
            )
        if n_segments > nt:
            raise DeepwaveValueError(
                f"n_segments ({n_segments}) cannot exceed the number of time "
                f"steps ({nt}); each segment must contain at least one step."
            )

    from deepwave._engine.storage_plan import plan_storage_slots
    from deepwave.introspection import _resolve_spec

    spec = _resolve_spec(propagator)
    propagator = spec.name
    if ndims not in spec.ndims:
        supported = ", ".join(str(d) for d in spec.ndims)
        raise DeepwaveValueError(
            f"estimate_memory: {propagator!r} does not support {ndims}-D "
            f"models (model_shape={tuple(shape_ints)}); supported ndims: "
            f"{supported}."
        )
    n_forward_wavefields = _spec_n_wavefields(spec, ndims, q_n_mechanisms)

    resolved_storage = resolve_storage_arguments(
        storage, storage_mode, storage_path, storage_compression
    )
    storage_mode = resolved_storage.mode
    storage_compression = resolved_storage.lossy_compression

    pml_width_list = set_pml_width(pml_width, ndims)
    accuracy = set_accuracy(accuracy)
    fd_pad_total = accuracy - 1 if spec.staggered else accuracy
    padded_shape = tuple(
        int(model_shape[d])
        + fd_pad_total
        + pml_width_list[2 * d]
        + pml_width_list[2 * d + 1]
        for d in range(ndims)
    )

    storage_shot_elements: int | None = None
    n_models = 1 if n_models_requiring_grad is None else n_models_requiring_grad
    if models_requiring_grad is not None:
        if isinstance(models_requiring_grad, (str, bytes)) or not isinstance(
            models_requiring_grad, abc.Sequence
        ):
            raise DeepwaveTypeError(
                "models_requiring_grad must be a sequence of model name strings, "
                f"got {type(models_requiring_grad).__name__}."
            )
        if n_models_requiring_grad is not None and n_models_requiring_grad != len(
            models_requiring_grad
        ):
            raise DeepwaveValueError(
                f"n_models_requiring_grad ({n_models_requiring_grad}) is inconsistent "
                "with "
                f"models_requiring_grad ({list(models_requiring_grad)}, "
                f"{len(models_requiring_grad)} models); pass only one of them."
            )
        names = _propagator_user_model_names(propagator, ndims)
        unrecognised = sorted(set(models_requiring_grad) - set(names))
        if unrecognised:
            raise DeepwaveValueError(
                f"Unrecognised model name(s) {unrecognised} in "
                f"models_requiring_grad for propagator {propagator!r}; "
                f"expected some of {list(names)}."
            )
        if len(set(models_requiring_grad)) != len(models_requiring_grad):
            raise DeepwaveValueError(
                "models_requiring_grad must not contain duplicates, but got "
                f"{list(models_requiring_grad)}."
            )
        slot_flags, n_model_grads = _grad_flags_for_names(
            propagator, models_requiring_grad, ndims, q_n_mechanisms
        )
        splan = plan_storage_slots(
            spec,
            slot_flags,
            ndims,
            padded_shape,
            accuracy,
            pml_width_list,
            storage_compression=bool(storage_compression),
            storage_dtype=resolved_storage.dtype,
            device_type=resolved_device.type,
        )
        n_storage_slots = sum(splan.slot_flags)
        storage_shot_elements = splan.total_shot_elements()
    else:
        n_storage_slots, n_model_grads, storage_shot_elements = (
            _propagator_worst_case_grad_plan(
                spec,
                propagator,
                n_models,
                ndims,
                padded_shape,
                accuracy,
                pml_width_list,
                bool(storage_compression),
                q_n_mechanisms,
                storage_dtype=resolved_storage.dtype,
                device_type=resolved_device.type,
            )
        )

    wf_elems, aux_elems = _wavefield_and_aux_elements(
        spec, ndims, q_n_mechanisms, padded_shape, accuracy, pml_width_list
    )
    return _estimate_memory_core(
        padded_shape=padded_shape,
        n_shots=n_shots,
        num_steps_stored=nt // model_gradient_sampling_interval,
        dtype=dtype,
        device=device,
        n_forward_wavefields=n_forward_wavefields,
        forward_wavefield_elements=wf_elems,
        n_storage_slots=n_storage_slots,
        n_model_grads=n_model_grads,
        storage_mode=_storage_mode_enum(storage_mode),
        storage_compression=bool(storage_compression),
        storage_dtype=resolved_storage.dtype,
        n_segments=n_segments,
        auxiliary_state_elements=aux_elems,
        storage_shot_elements=storage_shot_elements,
    )


def _grad_flags_for_names(
    propagator: str,
    models_requiring_grad: abc.Sequence[str],
    ndims: int,
    q_n_mechanisms: int = 1,
) -> tuple[list[bool], int]:
    names = _propagator_user_model_names(propagator, ndims)
    wanted = set(models_requiring_grad)
    module = _propagator_module(propagator)
    slot_flags_fn = cast("Callable[..., list[bool]]", module.storage_slot_flags)
    model_flags_fn = cast(
        "Callable[[abc.Sequence[bool], int], list[bool]]",
        module.internal_model_grad_flags,
    )
    req = [name in wanted for name in names]
    slots = (
        slot_flags_fn(req, ndims, n_mechanisms=q_n_mechanisms)
        if PropagatorSpec._fn_accepts_n_mechanisms(slot_flags_fn)  # noqa: SLF001
        else slot_flags_fn(req, ndims)
    )
    return list(slots), sum(model_flags_fn(req, ndims))


def _propagator_worst_case_grad_plan(
    spec: PropagatorSpec,
    propagator: str,
    n_models_requiring_grad: int,
    ndim: int,
    padded_shape: tuple[int, ...],
    accuracy: int,
    pml_width: abc.Sequence[int],
    storage_compression: bool,
    q_n_mechanisms: int = 1,
    *,
    storage_dtype: torch.dtype | None = None,
    device_type: str = "cuda",
) -> tuple[int, int, int | None]:
    from deepwave._engine.storage_plan import plan_storage_slots

    names = _propagator_user_model_names(propagator, ndim)
    if not 0 <= n_models_requiring_grad <= len(names):
        raise DeepwaveValueError(
            f"n_models_requiring_grad must be between 0 and {len(names)} for "
            f"propagator {propagator!r} (whose models are {list(names)}), but "
            f"got {n_models_requiring_grad}."
        )
    max_slots = max_grads = max_elems = 0
    for comb in itertools.combinations(range(len(names)), n_models_requiring_grad):
        slot_flags, model_grads = _grad_flags_for_names(
            propagator, [names[i] for i in comb], ndim, q_n_mechanisms
        )
        splan = plan_storage_slots(
            spec,
            slot_flags,
            ndim,
            padded_shape,
            accuracy,
            pml_width,
            storage_compression=storage_compression,
            storage_dtype=storage_dtype,
            device_type=device_type,
        )
        max_slots = max(max_slots, sum(splan.slot_flags))
        max_grads = max(max_grads, model_grads)
        max_elems = max(max_elems, splan.total_shot_elements())
    return max_slots, max_grads, max_elems


def _estimate_memory_core(
    *,
    padded_shape: tuple[int, ...],
    n_shots: int,
    num_steps_stored: int,
    dtype: torch.dtype,
    device: str | torch.device,
    n_forward_wavefields: int,
    forward_wavefield_elements: int | None = None,
    n_storage_slots: int,
    n_model_grads: int,
    storage_mode: _StorageModeEnum,
    storage_compression: bool,
    n_segments: int | None,
    auxiliary_state_elements: int,
    storage_shot_elements: int | None = None,
    storage_dtype: torch.dtype | None = None,
) -> MemoryEstimate:
    padded_elements = math.prod(padded_shape)
    dtype_size = 4 if dtype == torch.float32 else 8
    is_cuda = torch.device(device).type == "cuda"
    n_threads = 1 if is_cuda else max(1, torch.get_num_threads())
    live_wf_elements = (
        forward_wavefield_elements
        if forward_wavefield_elements is not None
        else n_forward_wavefields * padded_elements
    )
    forward_wavefields_bytes = live_wf_elements * n_shots * dtype_size

    tmp_batch = n_shots if is_cuda else min(n_shots, n_threads)
    gradient_scratch_bytes = (
        tmp_batch * padded_elements * dtype_size * n_model_grads
        if storage_mode != _StorageModeEnum.NONE and tmp_batch > 1
        else 0
    )

    if storage_mode == _StorageModeEnum.NONE or n_storage_slots == 0:
        history_bytes = staging_bytes = 0
    else:
        is_bf16 = storage_dtype == torch.bfloat16
        use_codec = bool(storage_compression) or is_bf16
        tot_elems = (
            storage_shot_elements
            if storage_shot_elements is not None
            else n_storage_slots * padded_elements
        )
        if is_bf16:
            per_step_bytes = n_shots * tot_elems * 2
            stage_uncomp_bytes = n_shots * tot_elems * dtype_size
        elif storage_compression:
            shot_bytes_comp = quantised_shot_bytes(
                padded_shape, dtype_size, numel=padded_elements
            )
            per_step_bytes = n_shots * shot_bytes_comp * n_storage_slots
            stage_uncomp_bytes = (
                n_shots * padded_elements * dtype_size * n_storage_slots
            )
        else:
            per_step_bytes = stage_uncomp_bytes = n_shots * tot_elems * dtype_size

        history_bytes = num_steps_stored * per_step_bytes
        if storage_mode == _StorageModeEnum.CPU:
            stage_mult = 2 if is_cuda else 1
            staging_bytes = stage_mult * stage_uncomp_bytes
            if use_codec:
                staging_bytes += stage_mult * per_step_bytes
        elif storage_mode == _StorageModeEnum.DISK:
            staging_bytes = stage_uncomp_bytes
            if use_codec:
                staging_bytes += per_step_bytes
            if is_cuda:
                staging_bytes += per_step_bytes
        else:
            staging_bytes = stage_uncomp_bytes if use_codec else 0

    auxiliary_state_bytes = 0
    if n_segments is not None and n_segments > 1:
        history_bytes //= n_segments
        n_states_held = n_segments if (n_storage_slots > 0 or n_model_grads > 0) else 1
        auxiliary_state_bytes = (
            n_states_held * n_shots * auxiliary_state_elements * dtype_size
        )
    backward_storage_bytes = history_bytes + staging_bytes

    return {
        "padded_model_shape": padded_shape,
        "padded_model_elements": padded_elements,
        "n_threads": n_threads,
        "forward_wavefields_bytes": forward_wavefields_bytes,
        "backward_storage_bytes": backward_storage_bytes,
        "gradient_scratch_bytes": gradient_scratch_bytes,
        "auxiliary_state_bytes": auxiliary_state_bytes,
        "total_bytes_lower_bound": (
            forward_wavefields_bytes
            + backward_storage_bytes
            + gradient_scratch_bytes
            + auxiliary_state_bytes
        ),
    }
