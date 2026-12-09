import time
from contextlib import ExitStack

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from falkon.ooc_ops.ooc_lauum import gpu_lauum
from falkon.options import FalkonOptions


def get_mat(order, dtype, N):
    torch.manual_seed(0)
    matrix = torch.randn((N, N), dtype=dtype)
    if order == "F":
        matrix = matrix.T
    return matrix


def test_large_lauum():
    dt = torch.float32
    Ns = [10_000, 20_000, 40_000, 60_000, 80_000]
    runs = 5
    do_profile = False
    basic_opt = FalkonOptions(compute_arch_speed=False, use_cpu=False)

    for N in Ns:
        for pin in [True]:
            for order in ["C", "F"]:
                torch.manual_seed(0)
                # C-contiguous (row-contiguous)
                mat = get_mat(order, dt, N)
                if pin:
                    mat = mat.pin_memory()

                print(f"Starting run with N={N}, order={order}, pin={pin}", flush=True)
                times = []
                prof = None 
                with ExitStack() as stack:
                    if do_profile:
                        prof = profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            schedule=torch.profiler.schedule(wait=runs - 2, warmup=1, active=1),
                            record_shapes=True,
                        )
                        stack.enter_context(prof)
                    for _ in range(runs):
                        t_start = time.time()
                        gpu_lauum(mat, upper=False, overwrite=True, write_opposite=True, opt=basic_opt)
                        torch.cuda.synchronize()
                        times.append(time.time() - t_start)
                        if do_profile:
                            assert prof is not None
                            prof.step()
                print(
                    f"MIN time({runs}), N={N}, pinned={pin}, "
                    f"dtype={dt}, order={order}: {np.min(times):.2f}s"
                )
                if do_profile:
                    assert prof is not None
                    prof.export_chrome_trace(f"trace_N{N}_pin{pin}_dt{dt}_{order}.json")


if __name__ == "__main__":
    test_large_lauum()
