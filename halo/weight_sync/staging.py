"""A weight-sync chunk staged once into the buffers a broadcast reads, for every communicator that sends it. Memory
held for staging is one chunk (the largest tensor, when it rides alone), however many servers receive it."""

import threading
import weakref
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext

import torch

from halo.weight_sync.chunking import WEIGHT_SYNC_CHUNK_BYTES
from halo.weight_sync.transport.packed_broadcast import (
    PACKED_BUFFER_BYTES,
    PACKED_NUM_BUFFERS,
    allocate_send_buffer,
    hold_for_stream,
    pack_tensors,
)

# Pre-size packed CUDA arenas up to WEIGHT_SYNC_CHUNK_BYTES only for real multi-MB chunks (avoids 1 GiB
# allocations in small unit tests while keeping zero reallocations during full model syncs).
_PACKED_ARENA_PRESIZE_THRESHOLD = 64 * 1024 * 1024


def _on(stream: torch.cuda.Stream | None) -> AbstractContextManager:
    return torch.cuda.stream(stream) if stream is not None else nullcontext()


def _record_ready(stream: torch.cuda.Stream | None) -> torch.cuda.Event | None:
    if stream is None:
        return None
    ready = torch.cuda.Event()
    ready.record(stream)
    return ready


class StagedChunk:
    """The tensors one chunk puts on the wire, in order, read-only to every sender. A sender queues its reads after
    :attr:`ready`, holds :attr:`wire` for its stream and reports the event its last read retires on."""

    def __init__(self, sources: Sequence[torch.Tensor], wire: list[torch.Tensor], ready: torch.cuda.Event | None):
        self.wire = wire
        self.ready = ready
        # Weak, so a staged chunk neither pins its snapshots nor matches a later sync's tensor at a reused address.
        self._sources = [weakref.ref(tensor) for tensor in sources]
        self._readers: list[torch.cuda.Event] = []
        self._lock = threading.Lock()

    @property
    def readers(self) -> list[torch.cuda.Event]:
        """The events recorded after each sender's reads of :attr:`wire`."""
        with self._lock:
            return list(self._readers)

    def add_reader(self, event: torch.cuda.Event) -> None:
        with self._lock:
            self._readers.append(event)

    def stages(self, tensors: Sequence[torch.Tensor]) -> bool:
        """Whether these are the very tensors this was staged from."""
        return len(tensors) == len(self._sources) and all(
            ref() is tensor for ref, tensor in zip(self._sources, tensors, strict=True)
        )


class ChunkStager(ABC):
    """Stages each chunk once and hands the same :class:`StagedChunk` to every caller of it, so concurrent senders
    share one buffer. A new chunk replaces the last, and :meth:`release` ends a sync."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._staged: StagedChunk | None = None

    @property
    @abstractmethod
    def staged_bytes(self) -> int:
        """Device bytes this stager holds for staging."""

    @abstractmethod
    def _stage(self, tensors: Sequence[torch.Tensor], readers: list[torch.cuda.Event]) -> StagedChunk:
        """Stage ``tensors`` on the current stream. ``readers`` are the events of the senders of the chunk this one
        replaces, which a reused buffer must wait on."""

    @abstractmethod
    def _drop_buffers(self) -> None:
        """Free what is held across chunks."""

    @property
    def _supports_prestage(self) -> bool:
        """Whether staging chunk ``k+1`` can safely overlap an in-flight broadcast of chunk ``k``."""
        return False

    def _find_staged(self, tensors: Sequence[torch.Tensor]) -> StagedChunk | None:
        if self._staged is not None and self._staged.stages(tensors):
            return self._staged
        return None

    def stage(self, chunk: Sequence[tuple[str, torch.Tensor]]) -> StagedChunk:
        """The staging of ``chunk``, made by whichever caller comes first. A snapshot must be complete."""
        tensors = [tensor for _, tensor in chunk]
        with self._lock:
            existing = self._find_staged(tensors)
            if existing is not None:
                return existing
            readers = [] if self._staged is None else self._staged.readers
            self._staged = None
            self._staged = self._stage(tensors, readers)
            return self._staged

    def release(self) -> None:
        """Drop the last chunk and every buffer; the senders must have queued their reads (the allocator keeps a block
        another stream still reads)."""
        with self._lock:
            self._staged = None
            self._drop_buffers()


class PackedChunkStager(ChunkStager):
    """A chunk packed tightly into byte buffers of the packed wire format, backed by a double-buffered reusable arena
    so chunk ``k+1`` packs into slot 1 on a dedicated stream while NCCL broadcasts chunk ``k`` from slot 0.
    Single-tensor packed groups (e.g. 1.06 GiB ``gate_up_proj`` banks) ride zero-copy directly on the wire, and
    multi-tensor groups pack in one vectorized ``torch.cat(..., out=buf)`` kernel."""

    def __init__(self, *, num_buffers: int = PACKED_NUM_BUFFERS, buffer_size_bytes: int = PACKED_BUFFER_BYTES) -> None:
        super().__init__()
        self._num_buffers = max(1, num_buffers)
        self._buffer_size_bytes = buffer_size_bytes
        self._arenas: list[torch.Tensor | None] = [None] * self._num_buffers
        self._slot_staged: list[StagedChunk | None] = [None] * self._num_buffers
        self._next_slot = 0
        self._stream: torch.cuda.Stream | None = None

    @property
    def _supports_prestage(self) -> bool:
        return self._num_buffers >= 2

    def _find_staged(self, tensors: Sequence[torch.Tensor]) -> StagedChunk | None:
        for staged in self._slot_staged:
            if staged is not None and staged.stages(tensors):
                return staged
        return super()._find_staged(tensors)

    @property
    def staged_bytes(self) -> int:
        arena_bytes = sum(arena.nbytes for arena in self._arenas if arena is not None)
        if arena_bytes:
            return arena_bytes
        return 0 if self._staged is None else sum(buffer.nbytes for buffer in self._staged.wire)

    def _stage(self, tensors: Sequence[torch.Tensor], readers: list[torch.cuda.Event]) -> StagedChunk:
        device = tensors[0].device
        if device.type != "cuda":
            staged = StagedChunk(tensors, pack_tensors(tensors, self._buffer_size_bytes), None)
            slot = self._next_slot
            self._next_slot = (slot + 1) % self._num_buffers
            self._slot_staged[slot] = staged
            return staged

        # Group tensors identically to ``pack_tensors`` (tight byte-for-byte packing, zero padding).
        groups: list[list[torch.Tensor]] = [[]]
        group_sizes: list[int] = [0]
        for tensor in tensors:
            flat = tensor.contiguous().view(torch.uint8).view(-1)
            groups[-1].append(flat)
            group_sizes[-1] += flat.numel()
            if group_sizes[-1] > self._buffer_size_bytes:
                groups.append([])
                group_sizes.append(0)
        if not groups[-1]:
            groups.pop()
            group_sizes.pop()

        slot = self._next_slot
        self._next_slot = (slot + 1) % self._num_buffers
        prev_in_slot = self._slot_staged[slot]
        slot_readers = [] if prev_in_slot is None else prev_in_slot.readers

        caller = torch.cuda.current_stream(device)
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        self._stream.wait_stream(caller)

        arena_needed = sum(g_size for group, g_size in zip(groups, group_sizes, strict=True) if len(group) > 1)
        arena: torch.Tensor | None = None
        if arena_needed > 0:
            for reader in slot_readers:
                self._stream.wait_event(reader)
            arena = self._arenas[slot]
            if arena is None or arena.numel() < arena_needed:
                size = (
                    max(arena_needed, WEIGHT_SYNC_CHUNK_BYTES)
                    if arena_needed >= _PACKED_ARENA_PRESIZE_THRESHOLD
                    else arena_needed
                )
                arena = allocate_send_buffer(size, device, pool_stream=caller, send_stream=self._stream)
                self._arenas[slot] = arena

        packed_buffers: list[torch.Tensor] = []
        offset = 0
        with _on(self._stream):
            for group, g_size in zip(groups, group_sizes, strict=True):
                if len(group) == 1:
                    # Zero-copy fast path: single-tensor group rides directly on the wire with no arena copy.
                    flat = group[0]
                    hold_for_stream(flat, self._stream)
                    packed_buffers.append(flat)
                else:
                    buf = arena[offset : offset + g_size]
                    torch.cat(group, dim=0, out=buf)
                    for flat in group:
                        hold_for_stream(flat, self._stream)
                    packed_buffers.append(buf)
                    offset += g_size
        staged = StagedChunk(tensors, packed_buffers, _record_ready(self._stream))
        self._slot_staged[slot] = staged
        return staged

    def _drop_buffers(self) -> None:
        self._arenas = [None] * self._num_buffers
        self._slot_staged = [None] * self._num_buffers
        self._next_slot = 0


class ArenaChunkStager(ChunkStager):
    """A chunk copied into one arena that every chunk of a sync reuses, as a block freed mid-chunk carries a pending
    NCCL event the next upload would wait on inside the allocator. The copies run on a stream of their own that waits
    for the previous chunk's senders."""

    def __init__(self) -> None:
        super().__init__()
        self._arena: torch.Tensor | None = None
        self._stream: torch.cuda.Stream | None = None

    @property
    def staged_bytes(self) -> int:
        return 0 if self._arena is None else self._arena.nbytes

    def _stage(self, tensors: Sequence[torch.Tensor], readers: list[torch.cuda.Event]) -> StagedChunk:
        device = tensors[0].device
        offsets: list[int] = []
        total = 0
        for tensor in tensors:
            offsets.append(total)
            # 256-byte aligned, a multiple of every dtype's size, so a uint8 slice views as the tensor.
            total += (tensor.nbytes + 255) // 256 * 256
        caller = None
        if device.type == "cuda":
            caller = torch.cuda.current_stream(device)
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=device)
            # The arena's block may last have been used on the caller's stream (``allocate_send_buffer``), and a
            # reused arena is still being read by the previous chunk's senders.
            self._stream.wait_stream(caller)
            for reader in readers:
                self._stream.wait_event(reader)
        if self._arena is None or self._arena.numel() < total:
            size = max(total, WEIGHT_SYNC_CHUNK_BYTES)
            if caller is None:
                self._arena = torch.empty(size, dtype=torch.uint8, device=device)
            else:
                self._arena = allocate_send_buffer(size, device, pool_stream=caller, send_stream=self._stream)
        views = []
        with _on(self._stream if caller is not None else None):
            for tensor, offset in zip(tensors, offsets, strict=True):
                view = self._arena[offset : offset + tensor.nbytes].view(tensor.dtype).view(tensor.shape)
                view.copy_(tensor, non_blocking=True)
                if caller is not None:
                    hold_for_stream(tensor, self._stream)
                views.append(view)
        return StagedChunk(tensors, views, _record_ready(self._stream if caller is not None else None))

    def _drop_buffers(self) -> None:
        self._arena = None
