import torch
import numpy as np
import argparse
import sys
import time
import torch.cuda.nvtx as nvtx


def add_with_transpose(T):
    """
    Core specification: Adds a tensor to its transpose.
    Because PyTorch operations are device-agnostic, this single
    function works identically for both CPU and GPU tensors.
    """
    return T + T.t()


# calculates bandwidth for CPU execution
def compute_bandwidth_GBs(N: int, elapsed_sec: float) -> float:
    # total = 3 * N^2 * 4 bytes
    bytes_total = 3 * N * N * 4
    return bytes_total / elapsed_sec / 1e9


# benchmarking for GPU using nvtx
def run_gpu_region(fn, tensor_gpu, label):
    # warmup
    for _ in range(2):
        out = fn(tensor_gpu)
    torch.cuda.synchronize()

    nvtx.range_push(label)
    for _ in range(5):
        out = fn(tensor_gpu)
    torch.cuda.synchronize()
    nvtx.range_pop()

    return out


def main():
    # handling arguments
    parser = argparse.ArgumentParser(
        description="Benchmark PyTorch tensor + transpose addition on CPU(eager) vs GPU(eager) vs GPU(inductor)."
    )
    parser.add_argument("-N", type=int, default=1024)
    args = parser.parse_args()
    N = args.N

    # check if cuda is available
    if not torch.cuda.is_available():
        print("CUDA not available.", file=sys.stderr)
        sys.exit(1)

    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(device)}", file=sys.stderr)
    print(f"Matrix size: {N} x {N}\n", file=sys.stderr)

    # Load input from stdin
    data = np.load(sys.stdin.buffer)
    T_np = data["A"].astype(np.float32)
    tensor_cpu = torch.from_numpy(T_np)
    tensor_gpu = tensor_cpu.to(device)

    # CPU eager
    t0 = time.perf_counter()
    result_cpu = add_with_transpose(tensor_cpu)
    t1 = time.perf_counter()
    elapsed = t1 - t0
    bandW = compute_bandwidth_GBs(N, elapsed)
    print(
        f"[CPU  eager]   time={elapsed:.6f} s  bandW={bandW:.3f} GB/s", file=sys.stderr
    )

    # GPU eager
    result_gpu = run_gpu_region(add_with_transpose, tensor_gpu, "gpu_eager")

    # GPU Inductor
    compiled_fn = torch.compile(add_with_transpose, backend="inductor")
    result_ind = run_gpu_region(compiled_fn, tensor_gpu, "gpu_inductor")

    # CPU and GPU eager output saved directly
    np.save(f"output_torch_cpu_N{N}.npy", result_cpu.numpy())
    np.save(f"output_torch_gpu_N{N}.npy", result_gpu.cpu().numpy())

    # Inductor result goes to stdout
    np.save(sys.stdout.buffer, result_ind.cpu().numpy())
    # If benchmarking then need to use the below to store the output of inductor
    # np.save(f"profile_output_torch_inductor_N{N}.npy", result_ind.cpu().numpy())


if __name__ == "__main__":
    main()
