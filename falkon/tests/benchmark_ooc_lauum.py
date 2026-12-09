import time
from contextlib import ExitStack

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from falkon.ooc_ops.ooc_lauum import gpu_lauum, _parallel_lauum_runner
from falkon.options import FalkonOptions
from falkon.utils import devices


def get_mat(order, dtype, N):
    torch.manual_seed(0)
    matrix = torch.randn((N, N), dtype=dtype)
    if order == "F":
        matrix = matrix.T
    return matrix


def test_large_lauum():
    dt = torch.float32
    Ns = [10_000, 20_000, 40_000, 60_000, 80_000]
    runs = 3
    do_profile = False
    basic_opt = FalkonOptions(compute_arch_speed=False, use_cpu=False)
    gpu_info = [v for k, v in devices.get_device_info(basic_opt).items() if k >= 0]
    for g in gpu_info:
        g.actual_free_mem = min((g.free_memory - 300 * 2**20) * 0.95, basic_opt.max_gpu_mem * 0.95)
    
    for ndevs in list(range(1, len(gpu_info) + 1)):
        for N in Ns:
            for in_core in [True, False]:
                for pin in [True]:
                    if in_core and not pin:
                        continue
                    for order in ["C", "F"]:
                        torch.manual_seed(0)
                        # C-contiguous (row-contiguous)
                        mat = get_mat(order, dt, N)
                        if in_core:
                            mat = mat.cuda()
                        elif pin:
                            mat = mat.pin_memory()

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
                                _parallel_lauum_runner(mat, write_opposite=True, gpu_info=gpu_info[:ndevs])
                                #gpu_lauum(mat, upper=False, overwrite=True, write_opposite=True, opt=basic_opt)
                                torch.cuda.synchronize()
                                times.append(time.time() - t_start)
                                if do_profile:
                                    assert prof is not None
                                    prof.step()
                        desc = f"MIN time({runs}), {ndevs} GPUs, N={N:6d}, "
                        if in_core:
                            desc += "in core   , "
                        else:
                            desc += "pinned    , " if pin else "not pinned, "
                        desc += f"dtype={dt}, order={order}: {np.min(times):.3f}s"
                        print(desc)
                        if do_profile:
                            assert prof is not None
                            prof.export_chrome_trace(f"trace_N{N}_pin{pin}_dt{dt}_{order}.json")


if __name__ == "__main__":
    test_large_lauum()
