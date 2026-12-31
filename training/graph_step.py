#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Cached CUDA graph manager for one training micro-step.

Captures student forward + frozen teacher forward + criterion + backward into a
single `torch.cuda.CUDAGraph`, keyed by the batch geometry / step options, and
replays it on subsequent micro-steps that share the same key:

  * static input staging buffers are filled with device copies of each batch,
  * parameter grads are preallocated once and zeroed in place inside the graph
    (callers must NOT call `opt.zero_grad(set_to_none=True)` on this path),
  * the first graph owns a private memory pool; later graphs reuse it via
    `pool=first_graph.pool()` so additional shapes / accumulation variants only
    add incremental memory,
  * loss tensors live in graph-owned buffers, so `step()` returns detached
    clones that stay valid across the next replay,
  * weight quantization / grid kernels are captured inside the graph and read
    the live parameter storage, so replays see in-place optimizer updates.

Falls back to eager when the per-batch conditions are not capturable
(ghost_guard, warmup_no_grad > 0) — the caller decides that via
`fallback_reason()` and logs once via `note_fallback()`.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from lite_model import LiteUpscaler
from losses import LiteCompositeLoss

_INPUT_KEYS = ("lr_color", "lr_depth", "lr_mv", "gt_color", "jitter", "exposure")
# Precomputed frozen-teacher targets (from a sample cache), staged as fp32.
_TEACHER_KEYS = ("t_out_mulaw", "t_out_linear", "t_out_steer")


class _GraphEntry:
    __slots__ = ("graph", "staging", "losses")

    def __init__(self, graph: torch.cuda.CUDAGraph, staging: Dict[str, torch.Tensor], losses: Dict[str, torch.Tensor]):
        self.graph = graph
        self.staging = staging
        self.losses = losses


class GraphStepManager:
    """Runs a full optimizer micro-step through a cached CUDA graph."""

    def __init__(
        self,
        student: LiteUpscaler,
        teacher: Optional[LiteUpscaler],
        criterion: LiteCompositeLoss,
        device: torch.device,
        *,
        anchor_weight: float = 0.0,
        anchor_ref: Optional[List[Tuple[torch.nn.Parameter, torch.Tensor, float]]] = None,
        warmup_iters: int = 2,
    ):
        if device.type != "cuda":
            raise ValueError("GraphStepManager requires a CUDA device")
        self.student = student
        self.teacher = teacher
        self.criterion = criterion
        self.device = device
        self.anchor_weight = float(anchor_weight)
        self.anchor_ref = anchor_ref
        self.anchor_params = [p for p, _, _ in anchor_ref] if anchor_ref else []
        self.anchor_p0s = [p0 for _, p0, _ in anchor_ref] if anchor_ref else []
        self.warmup_iters = int(warmup_iters)
        self._graphs: Dict[tuple, _GraphEntry] = {}
        self._pool = None
        self._capture_stream: Optional[torch.cuda.Stream] = None
        self._logged_fallbacks: set[str] = set()
        self._ensure_grads()

    def _ensure_grads(self) -> None:
        """Allocate persistent grad buffers (never replaced on the graph path)."""
        for p in self.student.parameters():
            if p.grad is None:
                p.grad = torch.zeros_like(p)

    def zero_grads_inplace(self) -> None:
        """Zero the preallocated grad buffers in place (used before eager fallback)."""
        self._ensure_grads()
        for p in self.student.parameters():
            p.grad.zero_()

    @staticmethod
    def fallback_reason(*, ghost_guard: bool, warmup_no_grad: int) -> Optional[str]:
        """Return why a micro-step cannot use a graph, or None when it can."""
        if ghost_guard:
            return "ghost_guard"
        if warmup_no_grad > 0:
            return "warmup_no_grad"
        return None

    def note_fallback(self, reason: str) -> None:
        if reason not in self._logged_fallbacks:
            self._logged_fallbacks.add(reason)
            print(f"[cuda-graph] eager fallback for {reason} micro-steps", flush=True)

    def _body(
        self,
        st: Dict[str, torch.Tensor],
        out_hw: Tuple[int, int],
        *,
        zero_grad: bool,
        accum: int,
        exp_check: bool,
        warmup_skip: int,
        spatial_skip: int,
    ) -> Dict[str, torch.Tensor]:
        if zero_grad:
            for p in self.student.parameters():
                p.grad.zero_()
        self.criterion.warmup_skip_frames = warmup_skip
        self.criterion.spatial_skip_frames = spatial_skip
        s_out = self.student.forward_sequence(
            st["lr_color"], st["lr_depth"], st["lr_mv"], st["jitter"], out_hw, st["exposure"],
            exp_check=exp_check,
        )
        t_out = None
        if "t_out_mulaw" in st:
            t_out = {"out_mulaw": st["t_out_mulaw"]}
            if "t_out_linear" in st:
                t_out["out_linear"] = st["t_out_linear"]
            if "t_out_steer" in st:
                t_out["steer"] = st["t_out_steer"]
        elif self.teacher is not None:
            with torch.inference_mode():
                t_out = self.teacher.forward_sequence(
                    st["lr_color"], st["lr_depth"], st["lr_mv"], st["jitter"], out_hw, st["exposure"],
                    exp_check=exp_check,
                )
            # Clone out of inference mode so the criterion can save them for backward.
            t_out = {k: v.clone() for k, v in t_out.items()}
        losses = self.criterion(
            s_out, st["lr_mv"], st["exposure"], gt_linear=st.get("gt_color"), teacher=t_out,
            lr_depth=st["lr_depth"], lr_color=st["lr_color"],
        )
        step_loss = losses["loss"]
        if self.anchor_ref is not None:
            diffs = torch._foreach_sub(self.anchor_params, self.anchor_p0s)
            sq = torch._foreach_mul(diffs, diffs)
            anc = torch.stack([d.mean() * inv_s2 for d, (_, _, inv_s2) in zip(sq, self.anchor_ref)]).sum() / float(len(self.anchor_ref))
            step_loss = step_loss + self.anchor_weight * anc
            losses["anchor"] = anc.detach()
            losses["loss"] = step_loss.detach()
        (step_loss / float(accum)).backward()
        return losses

    def _capture(
        self,
        batch: Dict[str, torch.Tensor],
        out_hw: Tuple[int, int],
        *,
        zero_grad: bool,
        accum: int,
        exp_check: bool,
        warmup_skip: int,
        spatial_skip: int,
    ) -> _GraphEntry:
        self._ensure_grads()
        params = list(self.student.parameters())
        # Warmup/capture execute the body, which accumulates into p.grad when
        # zero_grad=False; snapshot the incoming grads so the post-capture replay
        # accumulates exactly once on top of them.
        saved_grads = None if zero_grad else [p.grad.detach().clone() for p in params]
        staging: Dict[str, torch.Tensor] = {}
        for name in _INPUT_KEYS:
            src = batch.get(name)
            if src is None:
                continue
            dst = torch.empty(src.shape, device=self.device, dtype=src.dtype)
            dst.copy_(src, non_blocking=True)
            staging[name] = dst
        for name in _TEACHER_KEYS:
            src = batch.get(name)
            if src is None:
                continue
            dst = torch.empty(src.shape, device=self.device, dtype=torch.float32)
            dst.copy_(src, non_blocking=True)
            staging[name] = dst
        torch.cuda.synchronize()
        body = lambda: self._body(
            staging, out_hw, zero_grad=zero_grad, accum=accum,
            exp_check=exp_check, warmup_skip=warmup_skip, spatial_skip=spatial_skip,
        )
        # Warm up on the same side stream that capture will use (allocator warmup +
        # fills the per-shape grid cache outside the graph pool; autograd leaf stream
        # refs then point at the capturing stream, not the default stream).
        stream = self._capture_stream
        if stream is None:
            stream = torch.cuda.Stream()
            self._capture_stream = stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(self.warmup_iters):
                body()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        # `thread_local` capture mode: the DataLoader pin-memory thread records events
        # / copies host batches concurrently, which would invalidate a global capture.
        # The stale-stream override redirects autograd leaf stream refs left over from
        # earlier eager micro-steps (e.g. ghost_guard fallback) onto the capture stream.
        prev_override = torch._C._override_stale_capture_stream()
        torch.autograd.graph.set_override_stale_capture_stream(True)
        try:
            if self._pool is None:
                with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                    losses = body()
                self._pool = graph.pool()
            else:
                with torch.cuda.graph(graph, pool=self._pool, stream=stream, capture_error_mode="thread_local"):
                    losses = body()
        finally:
            torch.autograd.graph.set_override_stale_capture_stream(prev_override)
        torch.cuda.synchronize()
        if saved_grads is not None:
            with torch.no_grad():
                for p, g in zip(params, saved_grads):
                    p.grad.copy_(g)
        # Capture only records kernels; replay once so this step's grads/losses are live.
        graph.replay()
        return _GraphEntry(graph, staging, losses)

    def step(
        self,
        batch: Dict[str, torch.Tensor],
        out_hw: Tuple[int, int],
        *,
        zero_grad: bool,
        accum: int,
        exp_check: bool,
        warmup_skip: int,
        spatial_skip: int,
    ) -> Dict[str, torch.Tensor]:
        """Run one micro-step on the cached graph for this key (capturing on first use).

        `batch` holds CPU (or device) tensors for `_INPUT_KEYS`; `exp_check` must be
        the host-side exposure-change bool computed before the forward. Returns
        detached clones of the criterion metrics (+ `anchor` when configured).
        """
        lr_color = batch["lr_color"]
        key = (
            int(lr_color.shape[1]),
            (int(lr_color.shape[-2]), int(lr_color.shape[-1])),
            bool(exp_check),
            int(out_hw[0]),
            int(out_hw[1]),
            bool(zero_grad),
            int(accum),
            int(warmup_skip),
            int(spatial_skip),
        )
        entry = self._graphs.get(key)
        if entry is None:
            entry = self._capture(
                batch, out_hw, zero_grad=zero_grad, accum=accum,
                exp_check=exp_check, warmup_skip=warmup_skip, spatial_skip=spatial_skip,
            )
            self._graphs[key] = entry
        else:
            for name, dst in entry.staging.items():
                dst.copy_(batch[name], non_blocking=True)
            entry.graph.replay()
        return {k: v.detach().clone() for k, v in entry.losses.items()}
