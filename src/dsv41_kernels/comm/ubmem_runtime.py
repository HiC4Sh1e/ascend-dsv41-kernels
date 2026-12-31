# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-node TP8 BF16 SUM using one symmetric UbMem window per rank.

Construct the context collectively before capture. All ranks must submit the
same sequence of reductions, serialized on device, including across replays.
Only setup and teardown may synchronize. Device compilers load on demand.
A borrowed process group must outlive all graphs and windows.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from .config import (
    AIV_BLOCKS,
    BF16_BYTES,
    CACHE_LINE_BYTES,
    DMA_ELEMENTS,
    ENGRAM_AG_MAX_COLS,
    GATHER_DMA_BYTES,
    GREEDY_INBOX_OFFSET,
    LARGE_AG_AIV_BLOCKS,
    LARGE_AG_DMA_ELEMENTS,
    LARGE_AG_MAX_COLS,
    LARGE_AG_MAX_ROWS,
    MAX_GATHER_LOCAL_BYTES,
    MAX_GATHER_LOCAL_NUMEL,
    MAX_NUMEL,
    RESERVED_BYTES,
    SLOT_BYTES,
    TAGGED_GATHER_BASE,
    WINDOW_BYTES,
    WORLD_SIZE,
    UbMemConfig,
    large_ag_blocks,
)

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist

logger = logging.getLogger(__name__)
_DEFAULT_CONFIG = UbMemConfig()
# Capture state is local to the submitting context, never shared by
# concurrently built graphs. The recorded dependency runs on every replay.
_pending_producer = ContextVar("ubmem_pending_producer", default=None)


@contextmanager
def order_ubmem_after(stream: torch.npu.Stream) -> Iterator[None]:
    """Order the first window operation after an overlapping TP producer."""
    token = _pending_producer.set(stream)
    try:
        yield
    finally:
        _pending_producer.reset(token)


def wait_for_ubmem_producer() -> None:
    """Consume the pending stream dependency once for the next window launch."""
    producer = _pending_producer.get()
    if producer is not None:
        import torch

        torch.npu.current_stream().wait_stream(producer)
        _pending_producer.set(None)


def is_eligible(tensor: torch.Tensor, world_size: int) -> bool:
    """Check TP8 BF16 AllReduce layout only. Use ctx.can_all_reduce for stream eligibility."""
    import torch

    return (
        world_size == WORLD_SIZE
        and tensor.device.type == "npu"
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
        and 0 < tensor.numel() <= MAX_NUMEL
        and tensor.numel() % DMA_ELEMENTS == 0
    )


def hccl_group_name(group: dist.ProcessGroup, rank_in_group: int) -> str:
    """Resolve an HCCL name using the TP-local rank, including for subgroups."""
    import torch

    backend = group._get_backend(torch.device("npu"))
    return backend.get_hccl_comm_name(rank_in_group)


_NARROW_SHAPES = ((6, 640), (6, 3200), (12, 768), (6, 768))


def is_all_gather_eligible(tensor: torch.Tensor, world_size: int) -> bool:
    """Check small TP8 gather layout only. Use ctx.can_all_gather to include 2D transfers."""
    import torch

    allowed = (torch.bfloat16, torch.float16, torch.float32, torch.int16, torch.int32, torch.int64)
    nbytes = tensor.numel() * tensor.element_size()
    return (
        world_size == WORLD_SIZE
        and tensor.device.type == "npu"
        and tensor.dtype in allowed
        and tensor.is_contiguous()
        and 0 < nbytes <= MAX_GATHER_LOCAL_BYTES
        and nbytes % GATHER_DMA_BYTES == 0
    )


def _can_gather_2d(rows: int, cols: int, config: UbMemConfig) -> bool:
    if not (config.enable_large_ag_2d or (config.enable_engram_ag_2d and cols <= ENGRAM_AG_MAX_COLS)):
        return False
    return (
        (1 <= rows <= LARGE_AG_MAX_ROWS or (config.enable_large_ag_2d and (rows, cols) == (12, 768)))
        and LARGE_AG_DMA_ELEMENTS <= cols <= LARGE_AG_MAX_COLS
        and cols % LARGE_AG_DMA_ELEMENTS == 0
        and rows * cols * BF16_BYTES <= SLOT_BYTES
    )


def _agree(group: dist.ProcessGroup, device: torch.device, config: UbMemConfig, ready: bool, blocks: int) -> bool:
    """Agree on capability, host and wire protocol before connecting any links."""
    import socket

    import torch
    import torch.distributed as dist

    host = socket.gethostname().encode("utf-8")
    flags = [
        int(ready),
        blocks,
        config.poll_pause_cycles,
        int(config.enable_large_ag_2d),
        int(config.enable_engram_ag_2d),
        int(config.enable_zb_ag),
    ]
    local = torch.tensor(flags + list(host.ljust(256, b"\x00")), dtype=torch.int32, device=device)
    peers = [torch.empty_like(local) for _ in range(WORLD_SIZE)]
    dist.all_gather(peers, local, group=group)
    return ready and all(torch.equal(p, local) for p in peers)


def _initialize_peers(window, mapped):
    """Publish local virtual addresses in rank order and seed epoch one."""
    import torch

    from .._internal.vector import launch

    addresses = [peer.data_ptr() for peer in mapped]
    if (
        len(set(addresses)) != WORLD_SIZE
        or len(mapped) != WORLD_SIZE
        or any(not ptr or ptr % CACHE_LINE_BYTES for ptr in addresses)
        or any(
            peer.numel() != WINDOW_BYTES
            or peer.device != window.device
            or peer.dtype != torch.uint8
            or not peer.is_contiguous()
            for peer in mapped
        )
    ):
        raise RuntimeError("Invalid TP8 peer window mapping")
    if window.numel() != 4203008 or window.data_ptr() not in addresses:
        raise RuntimeError("Incompatible AscendC TP8 window")
    launch("ubmem_init", window, *addresses)


class UbMemWindowContext:
    """Own TP8 transport registrations, collective programs and two disjoint windows.

    Use create on all ranks before capture. The application must serialize
    overlapping streams with order_ubmem_after. Programs never own the groups.
    """

    @classmethod
    def create(
        cls,
        device_group: dist.ProcessGroup,
        cpu_group: dist.ProcessGroup | None,
        rank_in_group: int,
        config: UbMemConfig = _DEFAULT_CONFIG,
    ) -> UbMemWindowContext | None:
        """Register peers collectively or return None on every rank before connecting."""
        import torch
        import torch.distributed as dist

        if (
            not dist.is_initialized()
            or dist.get_backend(device_group) != "hccl"
            or dist.get_world_size(device_group) != WORLD_SIZE
        ):
            return None
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Initialize UbMem before ACLGraph capture")
        device = torch.device("npu", torch.npu.current_device())
        if cpu_group is not None and dist.get_world_size(cpu_group) != WORLD_SIZE:
            raise ValueError("The control group must cover the same TP8 ranks")
        ready = False
        blocks = 0
        try:
            if dist.get_rank(device_group) != rank_in_group:
                raise ValueError("Expected TP-local rank")
            vectors = torch.npu.get_stream_limit(torch.npu.current_stream())["vector_core_num"]
            blocks = large_ag_blocks(vectors) if config.enable_large_ag_2d or config.enable_engram_ag_2d else AIV_BLOCKS
            ready = 0 < blocks <= vectors and (cpu_group is None or dist.get_rank(cpu_group) == rank_in_group)
        except (ImportError, OSError, AttributeError, RuntimeError, ValueError) as exc:
            logger.warning("UbMem unavailable on rank %d: %s", rank_in_group, exc)
        supported = (
            _agree(cpu_group, torch.device("cpu"), config, ready, blocks)
            if cpu_group is not None
            else _agree(device_group, device, config, ready, blocks)
        )
        if not supported:
            logger.warning("TP8 ranks lack a common UbMem configuration, host or core quota")
            return None
        return cls(device_group, cpu_group, rank_in_group, device, config, blocks)

    def __init__(
        self,
        group: dist.ProcessGroup,
        cpu_group: dist.ProcessGroup | None,
        rank: int,
        device: torch.device,
        config: UbMemConfig,
        blocks: int,
    ) -> None:
        from . import ubmem_aot as runtime

        self.config = config
        self._device = device
        self._rank = rank
        self._gather_blocks = blocks
        self._closed = False
        self._connections = []
        self._programs = ExitStack()
        self._private = None
        self._large_ag_2d_program = self._strided_ag_2d_program = self._zb_ag_2d_program = None
        try:
            pause = config.poll_pause_cycles
            self._program = self._own(runtime.compile_all_reduce(poll_pause_cycles=pause))
            self._gather_program = self._own(runtime.compile_all_gather(poll_pause_cycles=pause))
            if config.enable_large_ag_2d or config.enable_engram_ag_2d:
                self._large_ag_2d_program = self._own(
                    runtime.compile_large_all_gather_2d(poll_pause_cycles=pause, blocks=blocks)
                )
                if config.enable_zb_ag:
                    self._zb_ag_2d_program = self._own(
                        runtime.compile_zb_all_gather_2d(poll_pause_cycles=pause, blocks=blocks)
                    )
                else:
                    self._strided_ag_2d_program = self._own(
                        runtime.compile_large_all_gather_2d(strided=True, poll_pause_cycles=pause, blocks=blocks)
                    )
            self._window = self.register_window(group, cpu_group)
            self._warmup(group)
            if self._zb_ag_2d_program is not None:
                self._init_private(group, cpu_group, runtime)
        except Exception:
            self.close()
            raise

    def _own(self, program):
        if hasattr(program, "close"):
            self._programs.callback(program.close)
        return program

    def register_window(self, group, cpu_group):
        """Exchange one torch-npu IPC export per reader before graph capture."""
        import torch
        import torch.distributed as dist
        from torch.multiprocessing.reductions import reduce_tensor
        from torch_npu.multiprocessing.reductions import rebuild_npu_tensor

        control = cpu_group if cpu_group is not None else group
        storage = torch.empty(RESERVED_BYTES + WINDOW_BYTES, dtype=torch.uint8, device=self._device)
        window = storage[RESERVED_BYTES:]
        torch.npu.synchronize(self._device)
        # Each reduction transfers a single IPC reference. Sharing one handle
        # tuple among seven readers would release its refcount seven times.
        try:
            exports = [None if peer == self.rank else reduce_tensor(window)[1] for peer in range(WORLD_SIZE)]
        except Exception as exc:
            exports = str(exc)
        peers = [None] * WORLD_SIZE
        dist.all_gather_object(peers, exports, group=control)
        if any(isinstance(handles, str) for handles in peers):
            raise RuntimeError(
                f"TP8 IPC export failed on ranks {[i for i, h in enumerate(peers) if isinstance(h, str)]}"
            )
        mapped = []
        error = None
        try:
            for owner, handles in enumerate(peers):
                if owner == self.rank:
                    mapped.append(window)
                else:
                    args = list(handles[self.rank])
                    # The storage device in torch-npu's rebuild tuple is local to the reader.
                    args[6] = self._device.index
                    mapped.append(rebuild_npu_tensor(*args))
            _initialize_peers(window, mapped)
            torch.npu.synchronize(self._device)
        except Exception as exc:
            error = exc
        # No rank may enter a polling kernel if another failed to map a peer.
        status = torch.tensor(int(error is None), device="cpu" if cpu_group is not None else self._device)
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=control)
        if not status.item():
            raise RuntimeError("TP8 IPC mapping failed before collective startup") from error
        self._connections.append(mapped)
        return window

    def _warmup(self, group):
        import torch
        import torch.distributed as dist

        valid = torch.ones((), device=self._device, dtype=torch.int32)
        x = torch.ones((6, 5120), device=self._device, dtype=torch.bfloat16)
        y = torch.empty_like(x)
        self._program(x.view(-1), y.view(-1), self._window, self.rank)
        valid.mul_((y == WORLD_SIZE).all().to(valid.dtype))
        expected = torch.arange(1, WORLD_SIZE + 1, device=self._device, dtype=torch.int32).to(x.dtype)
        local = torch.full((5120,), self.rank + 1, device=self._device, dtype=x.dtype)
        out = torch.empty((WORLD_SIZE, 5120), device=self._device, dtype=x.dtype)
        self._gather_program(local, out.view(-1), self._window, self.rank)
        valid.mul_((out == expected[:, None]).all().to(valid.dtype))
        if self._large_ag_2d_program is not None:
            local = torch.full((2, 64), self.rank + 1, device=self._device, dtype=x.dtype)
            out = torch.empty((2, WORLD_SIZE, 64), device=self._device, dtype=x.dtype)
            self._large_ag_2d_program(local.view(-1), out.view(-1), self._window, self.rank, 2, 64)
            valid.mul_((out == expected[None, :, None]).all().to(valid.dtype))
        dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=group)
        if not valid.item():
            raise RuntimeError("TP8 collective startup self-check failed")

    def _init_private(self, group, cpu_group, runtime):
        # Untagged BF16 can forge a valid packet. Use an independent zeroed window.
        import torch
        import torch.distributed as dist

        rank = self.rank
        window = self.register_window(group, cpu_group)
        # One bank per shape and parity. Keep separate per-stripe counters.
        programs = {}
        base = TAGGED_GATHER_BASE
        for rows, cols in _NARROW_SHAPES:
            end = base + 4096 + 2 * WORLD_SIZE * rows * cols * 4
            if end > GREEDY_INBOX_OFFSET:
                raise RuntimeError("Insufficient OPT-62 space")
            programs[rows, cols] = self._own(runtime.compile_opt62(rows, cols, base))
            base = end

        # Prime each specialization collectively. Commit only after all ranks pass.
        valid = torch.ones((), device=self._device, dtype=torch.int32)
        for (rows, cols), program in programs.items():
            x = torch.full((rows * cols,), rank + 1, dtype=torch.bfloat16, device=self._device)
            y = torch.empty(rows * WORLD_SIZE * cols, dtype=x.dtype, device=self._device)
            program(x, y, window, rank)
            expected = torch.arange(1, WORLD_SIZE + 1, device=self._device, dtype=torch.int32).to(x.dtype)
            valid.mul_((y.view(rows, WORLD_SIZE, cols) == expected.view(1, -1, 1)).all().to(valid.dtype))
        dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=group)
        if not valid.item():
            raise RuntimeError("OPT-62 startup all-gather mismatch")
        self._private = window, programs

    @property
    def rank(self) -> int:
        """TP-local rank in the peer table."""
        return self._rank

    @property
    def world_size(self) -> int:
        """Number of ranks in the registered domain."""
        return WORLD_SIZE

    @property
    def window(self) -> torch.Tensor:
        """Aligned uint8 main window for fused collective kernels."""
        if self._closed:
            raise RuntimeError("UbMem context is closed")
        return self._window

    def private_window(self) -> torch.Tensor:
        """Tagged inbox for the agreed tight-layout gather, verify and draft protocols."""
        if self._closed or self._private is None:
            raise RuntimeError("A live zero-barrier gather context is required")
        return self._private[0]

    def _on_current_device(self, tensor: torch.Tensor) -> bool:
        import torch

        return not self._closed and tensor.device == self._device and torch.npu.current_device() == self._device.index

    def can_all_reduce(self, tensor: torch.Tensor) -> bool:
        """Check TP8 BF16 SUM on the current stream without consuming a producer fence."""
        return (
            self._on_current_device(tensor)
            and is_eligible(tensor, WORLD_SIZE)
            and self._platform_info()["vector_core_num"] >= AIV_BLOCKS
        )

    def can_all_gather(self, tensor: torch.Tensor, dim: int = -1) -> bool:
        """Check all_gather_dim, including the negotiated BF16 grid, without launching work."""
        if dim < 0:
            dim += tensor.ndim
        if not 0 <= dim < tensor.ndim or not self._on_current_device(tensor):
            return False
        return self._use_2d_gather(tensor, dim) or (
            is_all_gather_eligible(tensor, WORLD_SIZE) and self._platform_info()["vector_core_num"] >= AIV_BLOCKS
        )

    @staticmethod
    def _platform_info():
        import torch

        return torch.npu.get_stream_limit(torch.npu.current_stream())

    def prepare_launch(self, tensor: torch.Tensor, *, aiv: int = LARGE_AG_AIV_BLOCKS, aic: int = 0) -> None:
        """Validate placement and current stream quota, then consume the producer fence."""
        if not self._on_current_device(tensor):
            raise RuntimeError("Expected the live UbMem context on the current device")
        quota = self._platform_info()
        if quota["vector_core_num"] < aiv or (aic and quota["cube_core_num"] < aic):
            raise RuntimeError("Insufficient resident cores for the collective barrier")
        wait_for_ubmem_producer()

    def all_reduce(self, tensor: torch.Tensor, out: torch.Tensor | None = None) -> None:
        """Enqueue SUM into caller storage. Omitting out reduces in place."""
        if self._closed:
            raise RuntimeError("UbMem context is closed")
        if tensor.device != self._device or not is_eligible(tensor, WORLD_SIZE):
            raise ValueError("Expected a small contiguous BF16 tensor on the context NPU")
        if out is None:
            out = tensor
        elif out.device != self._device or out.shape != tensor.shape or not is_eligible(out, WORLD_SIZE):
            raise ValueError("UbMem output must match the input and be contiguous")
        self.prepare_launch(tensor, aiv=AIV_BLOCKS)
        self._program(tensor.view(-1), out.view(-1), self._window, self._rank)

    def all_gather(self, tensor: torch.Tensor, out: torch.Tensor) -> None:
        """Enqueue 1-hop TP8 AllGather from local slice `tensor` into `[8, *tensor.shape]` `out`."""
        if self._closed:
            raise RuntimeError("UbMem context is closed")
        import torch

        if (
            tensor.device != self._device
            or out.device != self._device
            or tensor.dtype != torch.bfloat16
            or out.dtype != torch.bfloat16
            or not tensor.is_contiguous()
            or not out.is_contiguous()
            or not (0 < tensor.numel() <= MAX_GATHER_LOCAL_NUMEL)
            or tensor.numel() % DMA_ELEMENTS != 0
            or out.numel() != tensor.numel() * WORLD_SIZE
        ):
            raise ValueError("Expected small contiguous BF16 tensors with out.numel() == 8 * tensor.numel()")
        self.prepare_launch(tensor, aiv=AIV_BLOCKS)
        self._gather_program(tensor.view(-1), out.view(-1), self._window, self._rank)

    def _use_2d_gather(self, tensor: torch.Tensor, dim: int) -> bool:
        import torch

        return (
            dim == 1
            and tensor.dtype == torch.bfloat16
            and tensor.is_contiguous()
            and (tensor.ndim == 2 or tensor.shape[1:] == (3, 256))
            and tensor.shape[0] > 0
            and _can_gather_2d(tensor.shape[0], tensor.numel() // tensor.shape[0], self.config)
            and self._platform_info()["vector_core_num"] >= self._gather_blocks
        )

    def all_gather_dim(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Gather aligned contiguous tensors along dim, preserving all dtype bits."""
        import torch

        if dim < 0:
            dim += tensor.ndim
        if not 0 <= dim < tensor.ndim:
            raise ValueError("Invalid gather dimension")
        if self._use_2d_gather(tensor, dim):
            flat = self.all_gather_last_dim_2d(tensor.view(tensor.shape[0], -1))
            return flat.view(tensor.shape[0], WORLD_SIZE * tensor.shape[1], *tensor.shape[2:])
        if not is_all_gather_eligible(tensor, WORLD_SIZE):
            raise ValueError("Expected a supported contiguous dtype and a 32-byte aligned TP8 payload")
        src_bf16 = tensor if tensor.dtype == torch.bfloat16 else tensor.view(torch.uint8).view(torch.bfloat16)
        if dim == 0:
            out = torch.empty(
                (WORLD_SIZE * tensor.shape[0], *tensor.shape[1:]),
                dtype=tensor.dtype,
                device=tensor.device,
            )
            out_bf16 = out if out.dtype == torch.bfloat16 else out.view(torch.uint8).view(torch.bfloat16)
            self.all_gather(src_bf16, out_bf16)
            return out
        gathered = torch.empty((WORLD_SIZE, *tensor.shape), dtype=tensor.dtype, device=tensor.device)
        gathered_bf16 = (
            gathered if gathered.dtype == torch.bfloat16 else gathered.view(torch.uint8).view(torch.bfloat16)
        )
        self.all_gather(src_bf16, gathered_bf16)
        perm = (*range(1, dim + 1), 0, *range(dim + 1, tensor.ndim + 1))
        out_shape = (*tensor.shape[:dim], WORLD_SIZE * tensor.shape[dim], *tensor.shape[dim + 1 :])
        return gathered.permute(perm).reshape(out_shape)

    def all_gather_last_dim_2d(self, tensor: torch.Tensor) -> torch.Tensor:
        """Gather contiguous BF16 [rows, cols] to [rows, 8*cols] on the agreed TP8 grid."""
        import torch

        if self._large_ag_2d_program is None:
            raise RuntimeError("2D AllGather is disabled")
        if (
            tensor.ndim != 2
            or tensor.dtype != torch.bfloat16
            or not tensor.is_contiguous()
            or not _can_gather_2d(*tensor.shape, self.config)
        ):
            raise ValueError("Unsupported TP8 2D gather layout")
        rows, cols = tensor.shape
        self.prepare_launch(tensor, aiv=self._gather_blocks)
        out = torch.empty((rows, WORLD_SIZE * cols), dtype=tensor.dtype, device=tensor.device)
        # Keep the existing wide-vocabulary pipeline. Only the narrow transfers
        # benefit from packing a peer's rows into a single DMA instruction.
        program = self._large_ag_2d_program
        if (rows, cols) in _NARROW_SHAPES:
            if self._zb_ag_2d_program is not None:
                private = self._private
                if private is not None:
                    window, programs = private
                    programs[rows, cols](tensor.view(-1), out.view(-1), window, self._rank)
                    return out
                program = self._zb_ag_2d_program
            elif self._strided_ag_2d_program is not None:
                program = self._strided_ag_2d_program
        program(tensor.view(-1), out.view(-1), self._window, self._rank, rows, cols)
        return out

    def close(self, *, drained: bool = False) -> None:
        """Skip local sync only after the caller has fenced all writers across ranks."""
        if self._closed:
            return
        if not drained:
            import torch

            torch.npu.synchronize(self._device)

        self._programs.close()
        self._private = None
        self._connections.clear()
        self._closed = True
