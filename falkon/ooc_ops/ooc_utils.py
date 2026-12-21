import math
from collections.abc import Callable, Sequence

import torch

from falkon.utils.device_copy import copy_to_device, copy_to_host

# Every stream the schedule uses has a role.
# one host-to-device and one device-to-host stream and one compute stream in both
# "bulk" and "critical" (high-priority) modes.
STREAM_ROLES = ("crit", "bulk", "h2d_crit", "h2d_bulk", "d2h_crit", "d2h_bulk")


def calc_block_sizes(max_block_size: int, num_devices: int, num_rows: int, min_blocks_per_device: int) -> list[int]:
    min_num_blocks = int(math.ceil(num_rows / max_block_size))
    num_blocks = max(min_num_blocks, num_devices, min_blocks_per_device)
    if num_blocks % num_devices != 0:  # even number of blocks per GPU
        num_blocks += num_devices - (num_blocks % num_devices)
    if num_blocks <= 0:
        raise RuntimeError(f"num_blocks expected > 0, found {num_blocks}")
    # Calculate a block size which evenly splits N
    block_size, extras = divmod(num_rows, num_blocks)
    block_sizes = extras * [block_size + 1] + (num_blocks - extras) * [block_size]

    return block_sizes


def calc_block_sizes3(
    max_block_size: int, num_devices: int, num_rows: int, preferred_block_size: int = 7000
) -> list[int]:
    # Shortcircuit small matrices
    if num_rows < 1024 and num_rows <= max_block_size:  # Single block on one GPU
        return [num_rows]
    # If we have very small block size, we don't want any block to be larger than it
    if preferred_block_size > max_block_size:
        preferred_block_size = max_block_size

    num_blocks = int(math.ceil(num_rows / preferred_block_size))

    # Ensure an even distribution of blocks between GPUs
    if num_blocks % num_devices != 0 and num_blocks < num_rows:  # even number of blocks per GPU
        added_blocks = num_devices - (num_blocks % num_devices)
        # Ensure that we don't get into num_blocks > num_rows, which then creates blocks of size 0.
        if num_blocks + added_blocks <= num_rows:
            num_blocks += added_blocks

    block_size, extras = divmod(num_rows, num_blocks)
    block_sizes = extras * [block_size + 1] + (num_blocks - extras) * [block_size]
    return block_sizes


class CudaRuntime:
    def __init__(self, devices: Sequence[int]):
        self.devices = [torch.device("cuda", d) for d in devices]
        self._roles = []
        for dev in self.devices:
            with torch.cuda.device(dev):
                roles = {r: torch.cuda.Stream(priority=0) for r in STREAM_ROLES}
                roles["crit"] = torch.cuda.Stream(priority=-1)
                current = torch.cuda.current_stream()
                for s in set(roles.values()):
                    s.wait_stream(current)  # start after the work already queued on this device
            self._roles.append(roles)

    @property
    def num_devices(self) -> int:
        return len(self.devices)

    def streams(self, d: int) -> dict[str, torch.cuda.Stream]:
        return self._roles[d]

    def alloc(self, d: int, numel: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(numel, dtype=dtype, device=self.devices[d])

    def launch(self, d: int, stream, fn: Callable[[], None]) -> None:
        with torch.cuda.device(self.devices[d]), torch.cuda.stream(stream):
            fn()

    def record(self, stream) -> torch.cuda.Event:
        ev = torch.cuda.Event()
        ev.record(stream)
        return ev

    def wait(self, d: int, stream, ev: torch.cuda.Event) -> None:
        stream.wait_event(ev)  # a no-op on the GPU if ev was recorded on the same stream

    def copy(self, d: int, stream, dst: torch.Tensor, src: torch.Tensor) -> None:
        """Asynchronous 2D copy between matrices that are both column-major or both row-major (any leading
        dimension), on ``stream``."""
        # The copies run on the current stream, and cudaMemcpy2DAsync needs the stream's device to be current
        with torch.cuda.stream(stream), torch.cuda.device(self.devices[d]):
            if src.is_cuda and not dst.is_cuda:
                copy_to_host(dst.shape[0], dst.shape[1], src, 0, 0, dst, 0, 0, non_blocking=True)
            else:  # host to device, or device to device
                copy_to_device(dst.shape[0], dst.shape[1], src, 0, 0, dst, 0, 0, non_blocking=True)

    def finish(self) -> None:
        for roles in self._roles:
            for s in set(roles.values()):
                s.synchronize()
